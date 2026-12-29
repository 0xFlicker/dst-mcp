//! Release throughput & footprint benchmark for `dst-sim` (`docs/RUNTIME_PLAN.md` §5).
//!
//! Measures cold/warm startup, episode reset latency, Lua heap before/after GC, process RSS,
//! and aggregate sim-sec/wall-sec (RT multiplier) across 1, 8, and 16 independent OS threads
//! running unmodified DST build-`768999` scripts.

use dst_anim::AnimCatalog;
use dst_core::{klei_hash, Guid};
use dst_lua::ScriptsArchive;
use dst_sim::{PhysicsBackendKind, SimConfig, SimPopulationMode, Simulation, WorldInput};
use dst_world::{load_dst_save, world_tiles, PopulationMode, ShardKind, WorldSource};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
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
        root.join("../../.local/scripts.zip"),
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
            ("walk_pre", 0xff, 30.0, 4),
            ("walk_loop", 0xff, 30.0, 20),
            ("walk_pst", 0xff, 30.0, 9),
            ("atk", 0xff, 30.0, 7),
            ("atk_pre", 0xff, 30.0, 7),
            ("paw_loop", 0xff, 30.0, 19),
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
            ("item_hat", 0xff, 30.0, 16),
            ("item_in", 0xff, 30.0, 16),
            ("item_out", 0xff, 30.0, 16),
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
        ],
    ))
    .unwrap();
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
        ("lantern", &[("idle_off", 4), ("idle_on", 4)][..]),
        ("log", &[("idle", 4)][..]),
        ("axe", &[("idle", 4)][..]),
        ("armor_wood", &[("anim", 4)][..]),
        ("carrot", &[("idle", 4)][..]),
        ("monstermeat", &[("idle", 4)][..]),
        ("meat_monster", &[("idle", 4)][..]),
        ("spider_gland", &[("idle", 4)][..]),
        ("silk", &[("idle", 4)][..]),
        ("twigs", &[("idle", 4)][..]),
        ("cutgrass", &[("idle", 4)][..]),
        ("flint", &[("idle", 4), ("sparkle", 12)][..]),
        ("rocks", &[("f1", 4), ("f2", 4), ("f3", 4), ("idle", 4)][..]),
        ("rock", &[("f1", 4), ("f2", 4), ("f3", 4), ("idle", 4)][..]),
        ("goldnugget", &[("idle", 4), ("sparkle", 12)][..]),
        ("pinecone", &[("idle", 4)][..]),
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

/// Returns `(current_live_mem_mib, lifetime_peak_rss_mib)` (`F-040`).
///
/// Current live physical footprint is queried via Mach `task_info(TASK_VM_INFO).phys_footprint`
/// on macOS (tracking resident + compressed anonymous pages without losing pages compressed by
/// macOS VM under multi-worker load) and `/proc/self/statm` RSS on Linux, so each benchmark
/// configuration reports its actual live memory at the synchronized hold point rather than a
/// stale process-lifetime high-water mark.
fn sample_rss_mib() -> (f64, f64) {
    let live_mib = current_live_rss_mib();
    let peak_mib = lifetime_peak_rss_mib();
    (live_mib, peak_mib)
}

fn current_live_rss_mib() -> f64 {
    #[cfg(target_os = "macos")]
    {
        // Mach `task_vm_info` rev1 (`TASK_VM_INFO = 22`, `TASK_VM_INFO_REV1_COUNT = 38 natural_t = 152 bytes`).
        #[repr(C)]
        struct TaskVmInfoRev1 {
            virtual_size: u64,
            region_count: i32,
            page_size: i32,
            resident_size: u64,
            resident_size_peak: u64,
            device: u64,
            device_peak: u64,
            internal: u64,
            internal_peak: u64,
            external: u64,
            external_peak: u64,
            reusable: u64,
            reusable_peak: u64,
            purgeable_volatile_pmap: u64,
            purgeable_volatile_resident: u64,
            purgeable_volatile_virtual: u64,
            compressed: u64,
            compressed_peak: u64,
            compressed_lifetime: u64,
            phys_footprint: u64,
        }
        const TASK_VM_INFO: u32 = 22;
        extern "C" {
            static mach_task_self_: u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut TaskVmInfoRev1,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        let mut info = std::mem::MaybeUninit::<TaskVmInfoRev1>::zeroed();
        let mut count = (std::mem::size_of::<TaskVmInfoRev1>() / std::mem::size_of::<u32>()) as u32;
        // SAFETY: `mach_task_self_` is the current process Mach task port and `info` has exact
        // `TASK_VM_INFO_REV1_COUNT` (38 `natural_t` = 152 bytes) layout.
        let kr = unsafe { task_info(mach_task_self_, TASK_VM_INFO, info.as_mut_ptr(), &mut count) };
        if kr == 0 {
            let v = unsafe { info.assume_init() };
            let bytes = if v.phys_footprint > 0 {
                v.phys_footprint
            } else {
                v.resident_size
            };
            return bytes as f64 / (1024.0 * 1024.0);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(rss_pages) = statm
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<f64>().ok())
            {
                extern "C" {
                    fn sysconf(name: i32) -> isize;
                }
                // _SC_PAGESIZE = 30 on Linux
                let page_bytes = unsafe { sysconf(30) }.max(4096) as f64;
                return (rss_pages * page_bytes) / (1024.0 * 1024.0);
            }
        }
    }
    0.0
}

fn lifetime_peak_rss_mib() -> f64 {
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

/// Hints the OS allocator to purge idle freed arenas between benchmark configurations so a
/// preceding 16-thread row does not leave stale resident free-list pages in a subsequent 1-thread
/// live RSS measurement (`F-040`).
fn release_unused_allocator_memory() {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: Passing NULL requests pressure relief across all default malloc zones.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: Releases top-of-heap free pages back to the kernel without touching live objects.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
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

struct SyncState {
    ready: usize,
    finished: usize,
    release_drop: bool,
    aborted: bool,
}

struct CancellableSync {
    lock: Mutex<SyncState>,
    cvar: Condvar,
    total: usize,
}

impl CancellableSync {
    fn new(total: usize) -> Self {
        Self {
            lock: Mutex::new(SyncState {
                ready: 0,
                finished: 0,
                release_drop: false,
                aborted: false,
            }),
            cvar: Condvar::new(),
            total,
        }
    }

    fn abort(&self) {
        let mut st = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        st.aborted = true;
        self.cvar.notify_all();
    }

    fn arrive_and_wait_start(&self) -> bool {
        let mut st = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        st.ready += 1;
        if st.ready >= self.total {
            self.cvar.notify_all();
        }
        while st.ready < self.total && !st.aborted {
            st = self.cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        !st.aborted
    }

    fn arrive_done_and_hold_live(&self) {
        let mut st = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        st.finished += 1;
        if st.finished >= self.total {
            self.cvar.notify_all();
        }
        while !st.release_drop && !st.aborted {
            st = self.cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn wait_all_done_sample_and_release<T>(
        &self,
        sample_fn: impl FnOnce() -> T,
    ) -> Result<T, ()> {
        let mut st = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while st.finished < self.total && !st.aborted {
            st = self.cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        let aborted = st.aborted;
        let sample = if !aborted { Some(sample_fn()) } else { None };
        st.release_drop = true;
        self.cvar.notify_all();
        sample.ok_or(())
    }
}

struct AbortOnDrop<'a> {
    sync: &'a CancellableSync,
    armed: bool,
}

impl<'a> AbortOnDrop<'a> {
    fn new(sync: &'a CancellableSync) -> Self {
        Self { sync, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.sync.abort();
        }
    }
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
    let sync = Arc::new(CancellableSync::new(threads));
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let f = Arc::clone(&make_sim);
        let s = Arc::clone(&sync);
        handles.push(std::thread::spawn(move || {
            let mut guard = AbortOnDrop::new(&s);
            let mut sim = f(tid);
            sim.step_ticks(warmup_ticks).unwrap();
            if !s.arrive_and_wait_start() {
                return None;
            }
            let t0 = Instant::now();
            sim.step_ticks(timed_ticks_per_thread).unwrap();
            let dt = t0.elapsed();
            let heap_kib = lua_heap_kib(&sim, false);
            let live_ents = sim.host().state().borrow().entities.iter_valid().count();
            // Hold `sim` alive until main thread samples live RSS (`F-040`), then drop cleanly!
            guard.disarm();
            s.arrive_done_and_hold_live();
            drop(sim);
            Some((dt, heap_kib, live_ents))
        }));
    }

    let (live_rss_mib, peak_rss_mib) = sync
        .wait_all_done_sample_and_release(sample_rss_mib)
        .expect("benchmark worker failed or panicked before completion");

    let mut max_secs = 0.0f64;
    let mut sum_heap_kib = 0.0f64;
    let mut min_ents = usize::MAX;
    for h in handles {
        let (dt, heap, ents) = h
            .join()
            .expect("worker thread panicked")
            .expect("worker aborted");
        max_secs = max_secs.max(dt.as_secs_f64());
        sum_heap_kib += heap;
        min_ents = min_ents.min(ents);
    }
    let total_ticks = threads as u64 * timed_ticks_per_thread;
    let total_sim_secs = total_ticks as f64 / 30.0;
    let rt_mult = total_sim_secs / max_secs;
    let ticks_per_sec = total_ticks as f64 / max_secs;
    let us_per_tick = (max_secs * 1e6) / (timed_ticks_per_thread as f64);
    println!(
        "{label:32} | {threads:2}T | ents={min_ents:4} | {total_ticks:7} ticks in {:6.1} ms | {:9.0} ticks/s | {:7.1}x RT | {:6.1} us/tick/worker | Lua heap {:5.2} MiB/w | live RSS {:6.1} MiB (peak {:6.1} MiB)",
        max_secs * 1e3,
        ticks_per_sec,
        rt_mult,
        us_per_tick,
        (sum_heap_kib / threads as f64) / 1024.0,
        live_rss_mib,
        peak_rss_mib
    );
    release_unused_allocator_memory();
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

    let (init_live_rss, init_peak_rss) = sample_rss_mib();
    println!(
        "Startup: scripts.zip={:.1} ms | cold_boot_total={:.1} ms | warm_sim_boot={:.1} ms | in_vm_reset={:.1} us | Lua heap pre/post GC={:.2}/{:.2} MiB | live RSS={:.1} MiB (peak={:.1} MiB)\n",
        t_zip.as_secs_f64() * 1e3,
        t_cold_total.as_secs_f64() * 1e3,
        t_warm_dt.as_secs_f64() * 1e3,
        reset_us,
        heap_pre_gc / 1024.0,
        heap_post_gc / 1024.0,
        init_live_rss,
        init_peak_rss,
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

    // 5. Real Live Save RoiCrop(64u) 426x426 World benchmark (populated with real hydrated entities around spawn_pos!)
    let save_path = repo_root().join(".local/live_harness/references/saves/master/0000000012");
    if save_path.exists() {
        let parsed_probe = load_dst_save(&save_path, None, Some(ShardKind::Surface), PopulationMode::FullWorld)
            .expect("probe live save spawn_pos");
        let spawn_center = parsed_probe.into_loaded_world().spawn_pos;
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
                        center: spawn_center,
                        radius: 64.0,
                    },
                    seed: 4000 + tid as u64,
                    physics_backend: backend,
                    ..SimConfig::default()
                };
                let mut sim = Simulation::new(cfg, Arc::clone(&s), Arc::clone(&a)).expect("boot save bench");
                assert!(
                    sim.world_summary().hydrated_entity_count >= 50
                        && sim.world_summary().hydrated_prefab_count > 0,
                    "expected populated RoiCrop(64u) with full gameplay prefabs around spawn_pos, got total={} full_prefabs={}",
                    sim.world_summary().hydrated_entity_count,
                    sim.world_summary().hydrated_prefab_count
                );
                let wg: u32 = sim
                    .host()
                    .lua()
                    .load(
                        r#"
                        local sx, sz = ...
                        local w = SpawnPrefab("wilson")
                        w.Transform:SetPosition(sx, 0, sz)
                        -- Equip lit lantern so night-phase saved worlds benchmark live active exploration
                        local lantern = SpawnPrefab("lantern")
                        if lantern then
                            w.components.inventory:GiveItem(lantern)
                            w.components.inventory:Equip(lantern)
                        end
                        table.insert(AllPlayers, w)
                        ThePlayer = w
                        return w.GUID
                        "#,
                    )
                    .call((spawn_center.x as f64, spawn_center.z as f64))
                    .unwrap();
                sim.set_player_guid(Some(Guid(wg)));
                sim.wake_entity(Guid(wg)).unwrap();
                sim
            });
        }
    }
}
