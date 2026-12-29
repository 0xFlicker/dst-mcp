//! Release throughput & footprint benchmark for `dst-sim` (`docs/RUNTIME_PLAN.md` §5).
//!
//! Measures cold/warm startup, episode reset latency, Lua heap before/after GC, process RSS,
//! and aggregate sim-sec/wall-sec (RT multiplier) across 1, 8, and 16 independent OS threads
//! running unmodified DST build-`768999` scripts.

use dst_anim::AnimCatalog;
use dst_core::{klei_hash, Guid};
use dst_lua::ScriptsArchive;
use dst_sim::{PhysicsBackendKind, SimConfig, SimPopulationMode, Simulation, WorldInput};
use dst_world::{world_tiles, ShardKind, WorldSource};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::time::Instant;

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
        root.join("../dst-mcp/.local/scripts.zip"),
    ]
    .into_iter()
    .find(|cand| cand.exists())
}

fn build_synthetic_anim_bin(bank: &str, clips: &[(&str, u8, f32, u32)]) -> Vec<u8> {
    let bank_hash = klei_hash(bank);
    let total_frames: u32 = clips.iter().map(|c| c.3).sum();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"ANIM");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&total_frames.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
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

fn bench_anim_catalog() -> Arc<AnimCatalog> {
    let mut cat = AnimCatalog::empty();
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "rook",
        &[
            ("idle", 0xff, 30.0, 68),
            ("atk", 0xff, 30.0, 7),
            ("atk_pre", 0xff, 30.0, 7),
            ("paw_loop", 0xff, 30.0, 19),
            ("gore", 0xff, 30.0, 18),
            ("taunt", 0xff, 30.0, 40),
            ("jump_atk_pre", 0xff, 30.0, 44),
            ("jump_atk_loop", 0xff, 30.0, 15),
            ("jump_atk_pst", 0xff, 30.0, 22),
            ("stun_pre", 0xff, 30.0, 15),
            ("stun_jump_pre", 0xff, 30.0, 14),
            ("stun_loop", 0xff, 30.0, 28),
            ("stun_pst", 0xff, 30.0, 74),
            ("death", 0xff, 30.0, 18),
        ],
    ))
    .unwrap();
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "wilson",
        &[
            ("idle_loop", 0xff, 30.0, 66),
            ("run_pre", 0xff, 30.0, 4),
            ("run_loop", 0xff, 30.0, 16),
            ("run_pst", 0xff, 30.0, 8),
            ("atk_pre", 0xff, 30.0, 6),
            ("atk", 0xff, 30.0, 19),
            ("item_hat", 0xff, 30.0, 16),
            ("hit", 0xff, 30.0, 21),
            ("death", 0xff, 30.0, 55),
        ],
    ))
    .unwrap();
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
        ],
    ))
    .unwrap();
    cat.insert_anim_bin(&build_synthetic_anim_bin(
        "pillar_ruins",
        &[("idle", 0xff, 30.0, 3), ("hit", 0xff, 30.0, 40)],
    ))
    .unwrap();
    Arc::new(cat)
}

fn lua_heap_kib(sim: &Simulation, gc_first: bool) -> f64 {
    let code = if gc_first {
        r#"collectgarbage("collect"); collectgarbage("collect"); return collectgarbage("count")"#
    } else {
        r#"return collectgarbage("count")"#
    };
    sim.host().lua().load(code).call(()).unwrap_or(0.0)
}

fn process_rss_mib() -> f64 {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Timeval {
            tv_sec: isize,
            tv_usec: isize,
        }
        #[repr(C)]
        struct Rusage {
            ru_utime: Timeval,
            ru_stime: Timeval,
            ru_maxrss: isize,
            _pad: [isize; 13],
        }
        extern "C" {
            fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
        let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
        // SAFETY: RUSAGE_SELF = 0; `ru` is valid writable stack storage matching POSIX struct rusage.
        let rc = unsafe { getrusage(0, ru.as_mut_ptr()) };
        if rc == 0 {
            let maxrss = unsafe { ru.assume_init().ru_maxrss } as f64;
            #[cfg(target_os = "macos")]
            {
                return maxrss / (1024.0 * 1024.0);
            }
            #[cfg(not(target_os = "macos"))]
            {
                return maxrss / 1024.0;
            }
        }
    }
    0.0
}

fn spawn_ag_arena_sim(
    scripts: Arc<ScriptsArchive>,
    anims: Arc<AnimCatalog>,
    backend: PhysicsBackendKind,
    seed: u64,
) -> Simulation {
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Caves,
            width: 64,
            height: 64,
            default_tile: world_tiles::MUD,
        },
        seed,
        physics_backend: backend,
        ..SimConfig::default()
    };
    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot AG bench sim");
    let (wg, mg): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            global("B_WILSON", "B_MINO", "B_PILLAR")
            local w = SpawnPrefab("wilson")
            w.Transform:SetPosition(10, 0, 0)
            w.components.health:SetMaxHealth(5000)
            w.components.health:SetCurrentHealth(5000)
            table.insert(AllPlayers, w)
            ThePlayer = w

            local m = SpawnPrefab("minotaur")
            m.Transform:SetPosition(0, 0, 0)
            m.components.combat:SetTarget(w)

            local p = SpawnPrefab("pillar_ruins")
            p.Transform:SetPosition(20, 0, 0)

            B_WILSON, B_MINO, B_PILLAR = w, m, p
            return w.GUID, m.GUID
            "#,
        )
        .call(())
        .unwrap();
    sim.set_player_guid(Some(Guid(wg)));
    sim.wake_entity(Guid(wg)).unwrap();
    sim.wake_entity(Guid(mg)).unwrap();
    sim
}

fn spawn_spider_combat_sim(
    scripts: Arc<ScriptsArchive>,
    anims: Arc<AnimCatalog>,
    backend: PhysicsBackendKind,
    seed: u64,
) -> Simulation {
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 64,
            height: 64,
            default_tile: world_tiles::GRASS,
        },
        seed,
        physics_backend: backend,
        ..SimConfig::default()
    };
    let mut sim = Simulation::new(cfg, scripts, anims).expect("boot spider bench sim");
    let (wg, sg): (u32, u32) = sim
        .host()
        .lua()
        .load(
            r#"
            global("B_WILSON", "B_SPIDER")
            local w = SpawnPrefab("wilson")
            w.Transform:SetPosition(0, 0, 0)
            w.components.health:SetMaxHealth(5000)
            w.components.health:SetCurrentHealth(5000)
            table.insert(AllPlayers, w)
            ThePlayer = w

            local s = SpawnPrefab("spider")
            s.Transform:SetPosition(8, 0, 0)
            s.components.combat:SetTarget(w)
            B_WILSON, B_SPIDER = w, s
            return w.GUID, s.GUID
            "#,
        )
        .call(())
        .unwrap();
    sim.set_player_guid(Some(Guid(wg)));
    sim.wake_entity(Guid(wg)).unwrap();
    sim.wake_entity(Guid(sg)).unwrap();
    sim
}

fn spawn_1000_hunger_sim(
    scripts: Arc<ScriptsArchive>,
    anims: Arc<AnimCatalog>,
    backend: PhysicsBackendKind,
    seed: u64,
) -> Simulation {
    let cfg = SimConfig {
        world: WorldInput::EmptyFlat {
            shard: ShardKind::Surface,
            width: 64,
            height: 64,
            default_tile: world_tiles::GRASS,
        },
        seed,
        physics_backend: backend,
        enable_activation_hysteresis: false,
        auto_reveal_minimap: false,
        ..SimConfig::default()
    };
    let sim = Simulation::new(cfg, scripts, anims).expect("boot 1000-ent sim");
    sim.exec_lua(
        r#"
        for i = 1, 1000 do
            local e = CreateEntity("mob_" .. i)
            e.entity:AddTransform()
            e.Transform:SetPosition((i % 32) - 16, 0, math.floor(i / 32) - 16)
            e:AddComponent("hunger")
            e.components.hunger:SetMax(150)
            e.components.hunger:SetRate(TUNING.WILSON_HUNGER_RATE)
        end
        "#,
    )
    .unwrap();
    sim
}

fn run_parallel_bench<F>(
    label: &str,
    threads: usize,
    warmup_ticks: u64,
    timed_ticks_per_thread: u64,
    make_sim: F,
) where
    F: Fn(usize) -> Simulation + Send + Sync + 'static,
{
    let make_sim = Arc::new(make_sim);
    let start_barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let f = Arc::clone(&make_sim);
        let b = Arc::clone(&start_barrier);
        handles.push(std::thread::spawn(move || {
            let mut sim = f(tid);
            sim.step_ticks(warmup_ticks).unwrap();
            b.wait();
            let t0 = Instant::now();
            sim.step_ticks(timed_ticks_per_thread).unwrap();
            let dt = t0.elapsed();
            let heap_kib = lua_heap_kib(&sim, false);
            (dt, heap_kib)
        }));
    }

    let mut max_secs = 0.0f64;
    let mut sum_heap_kib = 0.0f64;
    for h in handles {
        let (dt, heap) = h.join().unwrap();
        max_secs = max_secs.max(dt.as_secs_f64());
        sum_heap_kib += heap;
    }
    let total_ticks = threads as u64 * timed_ticks_per_thread;
    let total_sim_secs = total_ticks as f64 / 30.0;
    let rt_mult = total_sim_secs / max_secs;
    let ticks_per_sec = total_ticks as f64 / max_secs;
    let us_per_tick = (max_secs * 1e6) / (timed_ticks_per_thread as f64);
    println!(
        "{label:32} | {threads:2}T | {total_ticks:7} ticks in {:6.1} ms | {:9.0} ticks/s | {:7.1}x RT | {:6.1} us/tick/worker | Lua heap {:5.2} MiB/w | RSS {:6.1} MiB",
        max_secs * 1e3,
        ticks_per_sec,
        rt_mult,
        us_per_tick,
        (sum_heap_kib / threads as f64) / 1024.0,
        process_rss_mib()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let backend = if args.iter().any(|a| a == "--bullet3") {
        PhysicsBackendKind::Bullet3
    } else {
        PhysicsBackendKind::FastDst
    };
    let Some(zip_path) = find_scripts_zip() else {
        eprintln!("ERROR: scripts.zip not found (set DST_SCRIPTS_ZIP or place in .local/scripts.zip)");
        std::process::exit(1);
    };

    println!("=== dst-sim Release Throughput Benchmark (RUNTIME_PLAN.md §5) ===");
    println!("Backend: {:?} | Hardware threads: {}", backend, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));

    // 1. Cold startup (ScriptsArchive + AnimCatalog + first Simulation::new)
    let t_cold = Instant::now();
    let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).expect("load scripts.zip"));
    let t_zip = t_cold.elapsed();
    let anims = bench_anim_catalog();
    let mut sim0 = spawn_ag_arena_sim(Arc::clone(&scripts), Arc::clone(&anims), backend, 768999);
    let t_cold_total = t_cold.elapsed();

    // 2. Warm startup (Simulation::new reusing shared Arc<ScriptsArchive> + Arc<AnimCatalog>)
    let t_warm = Instant::now();
    let sim1 = spawn_ag_arena_sim(Arc::clone(&scripts), Arc::clone(&anims), backend, 769000);
    let t_warm_dt = t_warm.elapsed();
    let heap_pre_gc = lua_heap_kib(&sim1, false);
    let heap_post_gc = lua_heap_kib(&sim1, true);
    drop(sim1);

    // 3. In-VM fast episode reset latency (average of 200 resets)
    sim0.step_ticks(30).unwrap();
    let t_reset = Instant::now();
    for _ in 0..200 {
        sim0.exec_lua(
            r#"
            B_WILSON.Physics:Teleport(10, 0, 0)
            B_WILSON.components.health:SetCurrentHealth(5000)
            B_WILSON.sg:GoToState("idle")
            B_MINO.Physics:Teleport(0, 0, 0)
            B_MINO.components.health:SetCurrentHealth(5000)
            B_MINO.sg:GoToState("idle")
            "#,
        )
        .unwrap();
    }
    let reset_us = t_reset.elapsed().as_secs_f64() * 1e6 / 200.0;
    drop(sim0);

    println!(
        "Startup: scripts.zip={:.1} ms | cold_boot_total={:.1} ms | warm_sim_boot={:.1} ms | in_vm_reset={:.1} us | Lua heap pre/post GC={:.2}/{:.2} MiB | RSS={:.1} MiB\n",
        t_zip.as_secs_f64() * 1e3,
        t_cold_total.as_secs_f64() * 1e3,
        t_warm_dt.as_secs_f64() * 1e3,
        reset_us,
        heap_pre_gc / 1024.0,
        heap_post_gc / 1024.0,
        process_rss_mib(),
    );

    // 4. Parallel throughput sweeps: 1 vs 8 vs 16 OS threads
    for &threads in &[1usize, 8, 16] {
        let s = Arc::clone(&scripts);
        let a = Arc::clone(&anims);
        run_parallel_bench("AG Arena (real minotaur+wilson)", threads, 60, 1500, move |tid| {
            spawn_ag_arena_sim(Arc::clone(&s), Arc::clone(&a), backend, 1000 + tid as u64)
        });
    }
    for &threads in &[1usize, 8, 16] {
        let s = Arc::clone(&scripts);
        let a = Arc::clone(&anims);
        run_parallel_bench("Spider Combat (brain+SG+combat)", threads, 60, 1500, move |tid| {
            spawn_spider_combat_sim(Arc::clone(&s), Arc::clone(&a), backend, 2000 + tid as u64)
        });
    }
    for &threads in &[1usize, 8, 16] {
        let s = Arc::clone(&scripts);
        let a = Arc::clone(&anims);
        run_parallel_bench("1000-Ent Hunger+Scheduler", threads, 30, 900, move |tid| {
            spawn_1000_hunger_sim(Arc::clone(&s), Arc::clone(&a), backend, 3000 + tid as u64)
        });
    }

    // 5. Real Live Save RoiCrop(64u) 426x426 World benchmark (if local reference save exists)
    let save_path = repo_root().join(".local/live_harness/references/saves/master/0000000012");
    if save_path.exists() {
        for &threads in &[1usize, 8] {
            let s = Arc::clone(&scripts);
            let a = Arc::clone(&anims);
            let sp = save_path.clone();
            run_parallel_bench("Live Save RoiCrop(64u) 426x426", threads, 30, 900, move |tid| {
                let cfg = SimConfig {
                    world: WorldInput::Source(WorldSource::DstSave {
                        snapshot_path: sp.clone(),
                        user_session_path: None,
                        shard: ShardKind::Surface,
                    }),
                    population_mode: SimPopulationMode::RoiCrop {
                        center: dst_core::Vec3::ZERO,
                        radius: 64.0,
                    },
                    seed: 4000 + tid as u64,
                    physics_backend: backend,
                    ..SimConfig::default()
                };
                Simulation::new(cfg, Arc::clone(&s), Arc::clone(&a)).expect("boot save bench")
            });
        }
    }
}
