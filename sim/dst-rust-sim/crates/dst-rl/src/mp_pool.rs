//! Zero-copy real-Lua vector environment. Each child is the sole writer of
//! a contiguous range of rows. The parent writes inputs only between batches.
//! Pipes sleep while idle and detect a dead peer. Release/acquire sequence
//! numbers explicitly publish writes in both directions (also on ARM).
use std::env;
use std::ffi::{CStr, OsStr};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::mem::{size_of, MaybeUninit};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::ptr::NonNull;
use std::slice;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dst_lua::ScriptsArchive;

use crate::priv_obs::PRIV_DIM;
use crate::real_lua_env::validate_real_options;
use crate::zero_cheat::*;
use crate::{
    resolve_explicit_scripts_zip, NativeAction, NativeVerb, PoolOptions, RealLuaAssets, RealLuaEnv,
    RlError, MAX_POOL_BUFFER_BYTES,
};

fn ipc(source: io::Error) -> RlError {
    RlError::Io { path: None, source }
}

#[repr(C, align(128))]
struct WorkerCtrl {
    requested: AtomicU32,
    completed: AtomicU32,
}

const _: () = assert!(size_of::<WorkerCtrl>() == 128);

/// All regions are disjoint. An allocation is constructed only after checking
/// the public environment limit, with every dimension a fixed ABI constant.
struct Region<T> {
    offset: usize,
    count: usize,
    ty: PhantomData<T>,
}

impl<T> Region<T> {
    fn reserve(end: &mut usize, count: usize) -> Self {
        let offset = end.next_multiple_of(64.max(std::mem::align_of::<T>()));
        *end = offset + size_of::<T>() * count;
        Self {
            offset,
            count,
            ty: PhantomData,
        }
    }

    /// SAFETY: The caller owns the row for the borrow, in this region's
    /// mapping. All types used in this layout have valid all-zero values.
    unsafe fn row_mut<'a>(&self, base: NonNull<u8>, i: usize, width: usize) -> &'a mut [T] {
        debug_assert!(i < self.count / width);
        let start = base.as_ptr().add(self.offset).cast::<T>().add(i * width);
        slice::from_raw_parts_mut(start, width)
    }
}

struct Layout {
    actions: Region<NativeAction>,
    reset_mask: Region<u8>,
    reset_seeds: Region<u64>,
    obs: Region<f32>,
    ids: Region<u32>,
    masks: Region<u8>,
    rewards: Region<f32>,
    dones: Region<u8>,
    outcomes: Region<u8>,
    step_damage: Region<f32>,
    step_charlie_hits: Region<u32>,
    critic: Option<Region<f32>>,
    controls: Region<WorkerCtrl>,
    bytes: usize,
}

impl Layout {
    fn new(options: &PoolOptions) -> Result<Self, RlError> {
        validate_real_options(options)?;
        let n = options.num_envs as usize;
        let workers = options.num_workers.unwrap_or_else(|| {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            n.min(cores.min(16))
        });
        let mut size = 0;
        let layout = Self {
            actions: Region::reserve(&mut size, n),
            reset_mask: Region::reserve(&mut size, n),
            reset_seeds: Region::reserve(&mut size, n),
            obs: Region::reserve(&mut size, n * NATIVE_V1_FLAT_OBS_DIM),
            ids: Region::reserve(&mut size, n * NATIVE_V1_FLAT_ID_DIM),
            masks: Region::reserve(&mut size, n * NATIVE_V1_FLAT_MASK_DIM),
            rewards: Region::reserve(&mut size, n),
            dones: Region::reserve(&mut size, n),
            outcomes: Region::reserve(&mut size, n),
            step_damage: Region::reserve(&mut size, n),
            step_charlie_hits: Region::reserve(&mut size, n),
            critic: options
                .enable_priv_obs
                .unwrap_or(false)
                .then(|| Region::reserve(&mut size, n * PRIV_DIM)),
            controls: Region::reserve(&mut size, workers),
            bytes: size,
        };
        if size > MAX_POOL_BUFFER_BYTES {
            return Err(RlError::Pool("shared layout exceeds buffer limit".into()));
        }
        Ok(layout)
    }

    fn encode(&self, map: &mut Mapping, i: usize, env: &RealLuaEnv) -> Result<(), RlError> {
        // SAFETY: The shard owns row i during boot or after a request, before its
        // ack. No slice covering another worker's row is ever constructed.
        unsafe {
            self.outcomes.row_mut(map.ptr, i, 1)[0] =
                env.last_terminal_outcome().map_or(0, |o| o as u8);
            self.step_damage.row_mut(map.ptr, i, 1)[0] = env.last_step_damage();
            self.step_charlie_hits.row_mut(map.ptr, i, 1)[0] = env.last_step_charlie_hits();
            env.encode(
                self.obs.row_mut(map.ptr, i, NATIVE_V1_FLAT_OBS_DIM),
                self.ids.row_mut(map.ptr, i, NATIVE_V1_FLAT_ID_DIM),
                self.masks.row_mut(map.ptr, i, NATIVE_V1_FLAT_MASK_DIM),
                self.critic
                    .as_ref()
                    .map(|r| r.row_mut(map.ptr, i, PRIV_DIM)),
            )
        }
    }
}

#[derive(Debug)]
struct Mapping {
    ptr: NonNull<u8>,
    len: usize,
}

impl Mapping {
    fn new(file: &File, len: usize, writable: bool) -> Result<Self, RlError> {
        if len == 0
            || len > isize::MAX as usize
            || file.metadata().map_err(ipc)?.len() != len as u64
        {
            return Err(RlError::Pool("unexpected shared backing length".into()));
        }
        let prot = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: The coordinator never truncates an attached backing. mmap
        // returns a page-aligned address, including on 16 KiB page systems.
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                prot,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(ipc(io::Error::last_os_error()));
        }
        let Some(ptr) = NonNull::new(address.cast()) else {
            unsafe { libc::munmap(address, len) };
            return Err(RlError::Pool("null mapping".into()));
        };
        Ok(Self { ptr, len })
    }

    fn read<T>(&self, region: &Region<T>) -> &[T] {
        debug_assert!(region.offset + region.count * size_of::<T>() <= self.len);
        // SAFETY: read only for immutable inputs, atomic controls or when
        // workers are idle. Region is always from the matching layout.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr().add(region.offset).cast(), region.count) }
    }

    fn inputs<T>(&mut self, region: &Region<T>) -> &mut [T] {
        // SAFETY: coordinator only, while all workers are idle.
        unsafe { region.row_mut(self.ptr, 0, region.count) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: last local owner of this mapping.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

#[derive(Debug)]
struct SharedScripts(Mapping);

// SAFETY: this mapping is PROT_READ. The backing is fully populated and
// closed for writing before any child attaches, then unlinked at READY.
unsafe impl Send for SharedScripts {}
unsafe impl Sync for SharedScripts {}

impl AsRef<[u8]> for SharedScripts {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: the owner lives as long as ScriptsArchive's borrowed payloads.
        unsafe { slice::from_raw_parts(self.0.ptr.as_ptr(), self.0.len) }
    }
}

struct PrivateFile(PathBuf);

impl PrivateFile {
    fn create(dir: &Path, kind: &str) -> io::Result<(Self, File)> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        for _ in 0..32 {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("dst-rl-{}-{id}-{kind}", std::process::id()));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => return Ok((Self(path), file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "too many stale dst-rl files",
        ))
    }

    fn allocate(dir: &Path, bytes: usize) -> io::Result<(Self, File)> {
        let (backing, file) = Self::create(dir, "tensors")?;
        file.set_len(bytes as u64)?;
        #[cfg(target_os = "linux")]
        {
            // Avoid a later SIGBUS on a full, small /dev/shm in containers.
            let err = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, bytes as libc::off_t) };
            if err != 0 {
                return Err(io::Error::from_raw_os_error(err));
            }
        }
        Ok((backing, file))
    }

    fn tensors(bytes: usize) -> Result<(Self, Mapping), RlError> {
        #[cfg(target_os = "linux")]
        let shm = Self::allocate(Path::new("/dev/shm"), bytes)
            .or_else(|_| Self::allocate(&env::temp_dir(), bytes));
        #[cfg(not(target_os = "linux"))]
        let shm = Self::allocate(&env::temp_dir(), bytes);
        let (backing, file) = shm.map_err(ipc)?;
        Ok((backing, Mapping::new(&file, bytes, true)?))
    }

    fn scripts(options: &PoolOptions) -> Result<Self, RlError> {
        let archive = load_scripts(options)?;
        // Use the temp volume for large immutable files even on Linux. The
        // kernel shares its page cache across the workers.
        let (backing, file) = Self::create(&env::temp_dir(), "scripts").map_err(ipc)?;
        archive.write_flat(BufWriter::new(file)).map_err(ipc)?;
        Ok(backing)
    }

    fn unlink(mut self) -> Result<(), RlError> {
        fs::remove_file(&self.0).map_err(ipc)?;
        self.0.clear();
        Ok(())
    }
}

impl Drop for PrivateFile {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            if let Err(e) = fs::remove_file(&self.0) {
                eprintln!("dst-rl: removing private backing: {e}");
            }
        }
    }
}

fn attach(path: &Path, writable: bool, expected: Option<usize>) -> Result<Mapping, RlError> {
    let file = OpenOptions::new()
        .read(true)
        .write(writable)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| RlError::io(path, e))?;
    let meta = file.metadata().map_err(ipc)?;
    if !meta.is_file() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
        return Err(RlError::Pool(
            "worker requires a private regular file".into(),
        ));
    }
    let len = expected.unwrap_or(meta.len() as usize);
    Mapping::new(&file, len, writable)
}

pub fn load_scripts(options: &PoolOptions) -> Result<ScriptsArchive, RlError> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../.local/scripts.zip");
    let explicit = options
        .scripts_zip
        .as_ref()
        .map(Into::into)
        .or_else(|| env::var_os("DST_SCRIPTS_ZIP"));
    let path = resolve_explicit_scripts_zip(
        explicit,
        &[
            &repo,
            Path::new(".local/scripts.zip"),
            Path::new("../../.local/scripts.zip"),
        ],
    )
    .map_err(RlError::Pool)?
    .ok_or_else(|| RlError::Pool("set DST_SCRIPTS_ZIP or provide scripts_zip".into()))?;
    ScriptsArchive::load_zip(&path).map_err(|e| RlError::Sim(e.to_string()))
}

// Frames are smaller than PIPE_BUF and are always sent with a single write.
// Acknowledgements echo the command and monotonically increasing sequence.
const READY: u32 = 1;
const STEP: u32 = 2;
const RESET: u32 = 3;
const RESET_SEEDED: u32 = 4;
const SHUTDOWN: u32 = 5;
const STEP_MASKED: u32 = 6;
const STEP_SEEDED: u32 = 7;

fn frame(op: u32, seq: u32) -> [u8; 8] {
    (u64::from(op) | (u64::from(seq) << 32)).to_le_bytes()
}

// Rust and Python normally ignore SIGPIPE, but an embedding C process may
// use SIG_DFL. Linux has no F_SETNOSIGPIPE for pipes. Block the signal only
// on this thread across a write and consume it only when this write raised it.
#[cfg(target_os = "linux")]
fn send_command(input: &mut std::process::ChildStdin, bytes: &[u8; 8]) -> io::Result<()> {
    // SAFETY: all sigsets live through these synchronous calls. No global
    // signal handler is installed or changed, including on worker failure.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        let mut previous: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGPIPE);
        let code = libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut previous);
        if code != 0 {
            return Err(io::Error::from_raw_os_error(code));
        }
        let mut pending: libc::sigset_t = std::mem::zeroed();
        let was_pending =
            libc::sigpending(&mut pending) == 0 && libc::sigismember(&pending, libc::SIGPIPE) == 1;
        let result = input.write_all(bytes);
        if !was_pending && matches!(&result, Err(e) if e.kind() == io::ErrorKind::BrokenPipe) {
            let now = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            while libc::sigtimedwait(&set, std::ptr::null_mut(), &now) == -1
                && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted
            {}
        }
        let code = libc::pthread_sigmask(libc::SIG_SETMASK, &previous, std::ptr::null_mut());
        if code != 0 {
            return Err(io::Error::from_raw_os_error(code));
        }
        result
    }
}

#[cfg(not(target_os = "linux"))]
fn send_command(input: &mut std::process::ChildStdin, bytes: &[u8; 8]) -> io::Result<()> {
    input.write_all(bytes)
}

fn worker_path() -> Result<PathBuf, RlError> {
    if let Some(path) = env::var_os("DST_RL_WORKER_BIN") {
        let path = PathBuf::from(path);
        return path.canonicalize().map_err(|e| RlError::io(path, e));
    }
    let sibling = |path: &Path| path.with_file_name("dst-rl-worker");
    let mut info = MaybeUninit::<libc::Dl_info>::uninit();
    // SAFETY: the address belongs to this library and is live for this call.
    let addr = worker_path as *const () as *const libc::c_void;
    if unsafe { libc::dladdr(addr, info.as_mut_ptr()) } != 0 {
        let name = unsafe { info.assume_init().dli_fname };
        if !name.is_null() {
            let bytes = unsafe { CStr::from_ptr(name) }.to_bytes();
            let path = sibling(Path::new(OsStr::from_bytes(bytes)));
            if path.is_file() {
                return Ok(path);
            }
        }
    }
    let exe = env::current_exe().map_err(ipc)?;
    let direct = sibling(&exe);
    if direct.is_file() {
        return Ok(direct);
    }
    // Cargo integration binaries live under {debug,release}/{deps,build/.../out}.
    if let Some(dir) = exe.ancestors().find(|dir| {
        dir.file_name()
            .is_some_and(|s| s == "debug" || s == "release")
    }) {
        let path = dir.join("dst-rl-worker");
        if path.is_file() {
            return Ok(path);
        }
    }
    Err(RlError::Pool(
        "build dst-rl-worker or set DST_RL_WORKER_BIN".into(),
    ))
}

fn action_legal(action: NativeAction, mask: &[u8]) -> bool {
    let Some(verb) = NativeVerb::from_u8(action.verb) else {
        return false;
    };
    let dir = action.move_dir as usize;
    if dir >= NATIVE_V1_MOVE_ACTIONS
        || mask[NATIVE_V1_MASK_MOVE_OFFSET + dir] != 1
        || mask[NATIVE_V1_MASK_VERB_OFFSET + verb as usize] != 1
    {
        return false;
    }
    let i = action.arg1 as usize;
    let j = action.arg2 as usize;
    let one = |offset: usize, count: usize| i < count && j == 0 && mask[offset + i] == 1;
    let pair = |offset: usize, cols: usize| {
        i < NATIVE_V1_MAX_INV_SLOTS && j < cols && mask[offset + i * cols + j] == 1
    };
    match verb {
        NativeVerb::None => i == 0 && j == 0,
        NativeVerb::WorldPrimary => {
            one(NATIVE_V1_MASK_WORLD_PRIMARY_OFFSET, NATIVE_V1_MAX_ENT_SLOTS)
        }
        NativeVerb::WorldSecondary => one(
            NATIVE_V1_MASK_WORLD_SECONDARY_OFFSET,
            NATIVE_V1_MAX_ENT_SLOTS,
        ),
        NativeVerb::InvEquip => one(NATIVE_V1_MASK_INV_EQUIP_OFFSET, NATIVE_V1_MAX_INV_SLOTS),
        NativeVerb::InvUse => one(NATIVE_V1_MASK_INV_USE_OFFSET, NATIVE_V1_MAX_INV_SLOTS),
        NativeVerb::InvDrop => one(NATIVE_V1_MASK_INV_DROP_OFFSET, NATIVE_V1_MAX_INV_SLOTS),
        NativeVerb::InvApplyInv => {
            pair(NATIVE_V1_MASK_INV_APPLY_INV_OFFSET, NATIVE_V1_MAX_INV_SLOTS)
        }
        NativeVerb::InvApplyWorld => pair(
            NATIVE_V1_MASK_INV_APPLY_WORLD_OFFSET,
            NATIVE_V1_MAX_ENT_SLOTS,
        ),
        NativeVerb::Craft => one(NATIVE_V1_MASK_CRAFT_OFFSET, NATIVE_V1_MAX_REC_SLOTS),
    }
}

/// A synchronous batch barrier with flat, stable output addresses. A broken
/// worker poisons the entire pool. We cannot retry an already delivered RPC.
pub struct MpSimPool {
    layout: Layout,
    map: Mapping,
    workers: Vec<Child>,
    pollfds: Vec<libc::pollfd>,
    sequence: u32,
    allow_locked_test_eval: bool,
}

impl MpSimPool {
    #[cfg(test)]
    pub(crate) fn encoded_fixture(options: &PoolOptions, env: &RealLuaEnv) -> Self {
        // Exercise the real worker encoder and mapping with an in-process controlled episode.
        let layout = Layout::new(options).unwrap();
        let (_shm, mut map) = PrivateFile::tensors(layout.bytes).unwrap();
        layout.encode(&mut map, 0, env).unwrap();
        Self {
            layout,
            map,
            workers: Vec::new(),
            pollfds: Vec::new(),
            sequence: 1,
            allow_locked_test_eval: options.allow_locked_test_eval == Some(true),
        }
    }

    pub fn new(mut options: PoolOptions) -> Result<Self, RlError> {
        let layout = Layout::new(&options)?;
        let count = layout.controls.count;
        // Use the parent's resolved count even if child CPU affinities differ.
        options.num_workers = Some(count);
        let exe = worker_path()?;
        let config = serde_json::to_string(&options)?;
        if config.len() > 131072 {
            return Err(RlError::Pool("oversized worker configuration".into()));
        }
        let scripts = PrivateFile::scripts(&options)?;
        let (shm, map) = PrivateFile::tensors(layout.bytes)?;
        let mut pool = Self {
            layout,
            map,
            workers: Vec::with_capacity(count),
            pollfds: Vec::with_capacity(count),
            sequence: 1,
            allow_locked_test_eval: options.allow_locked_test_eval == Some(true),
        };
        for i in 0..count {
            let child = Command::new(&exe)
                .arg(std::process::id().to_string())
                .arg(i.to_string())
                .arg(&shm.0)
                .arg(&scripts.0)
                .arg(&config)
                .env("RAYON_NUM_THREADS", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| RlError::io(&exe, e))?;
            pool.workers.push(child);
            #[cfg(target_os = "macos")]
            {
                let fd = pool.workers[i].stdin.as_ref().unwrap().as_raw_fd();
                // Avoid SIGPIPE in an embedding application with a default
                // signal handler, without changing process-wide disposition.
                if unsafe { libc::fcntl(fd, libc::F_SETNOSIGPIPE, 1) } == -1 {
                    return Err(ipc(io::Error::last_os_error()));
                }
            }
        }
        let startup =
            Duration::from_secs(120 + 5 * (options.num_envs as u64).div_ceil(count as u64));
        if let Err(e) = pool.wait_for_acks(READY, startup) {
            pool.reap(false);
            return Err(e);
        }
        shm.unlink()?;
        scripts.unlink()?;
        Ok(pool)
    }

    pub fn num_envs(&self) -> usize {
        self.layout.actions.count
    }
    pub fn num_workers(&self) -> usize {
        self.layout.controls.count
    }
    pub fn obs_flat(&self) -> &[f32] {
        self.map.read(&self.layout.obs)
    }
    pub fn id_flat(&self) -> &[u32] {
        self.map.read(&self.layout.ids)
    }
    pub fn mask_flat(&self) -> &[u8] {
        self.map.read(&self.layout.masks)
    }
    pub fn outcomes(&self) -> &[u8] {
        self.map.read(&self.layout.outcomes)
    }
    pub fn step_damage(&self) -> &[f32] {
        self.map.read(&self.layout.step_damage)
    }
    pub fn step_charlie_hits(&self) -> &[u32] {
        self.map.read(&self.layout.step_charlie_hits)
    }
    pub fn priv_flat(&self) -> Option<&[f32]> {
        self.layout
            .critic
            .as_ref()
            .map(|region| self.map.read(region))
    }
    pub(crate) fn shared_range(&self) -> (usize, usize) {
        let addr = self.map.ptr.as_ptr() as usize;
        (addr, addr + self.map.len)
    }

    fn validate_locked_seeds(
        &self,
        seeds: Option<&[u64]>,
        mask: Option<&[u8]>,
    ) -> Result<(), RlError> {
        if !self.allow_locked_test_eval {
            return Ok(());
        }
        if let Some(s) = seeds {
            for (i, &seed) in s.iter().enumerate() {
                if mask.is_none_or(|m| m[i] != 0) && seed < 1_000_000 {
                    return Err(RlError::Pool(
                        "locked test evaluation requires held-out seeds >= 1_000_000".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn reset(&mut self, mask: Option<&[u8]>, seeds: Option<&[u64]>) -> Result<(), RlError> {
        let n = self.num_envs();
        if mask.is_some_and(|m| m.len() != n || m.iter().any(|&x| x > 1))
            || seeds.is_some_and(|s| s.len() != n)
        {
            return Err(RlError::Pool("invalid reset mask or seeds".into()));
        }
        // Validate held-out seeds in the coordinator before dispatching any worker command
        // so rejected seeds cannot crash worker processes or poison the pool.
        self.validate_locked_seeds(seeds, mask)?;
        let dst = self.map.inputs(&self.layout.reset_mask);
        if let Some(m) = mask {
            dst.copy_from_slice(m);
        } else {
            dst.fill(1);
        }
        if let Some(s) = seeds {
            self.map.inputs(&self.layout.reset_seeds).copy_from_slice(s);
            self.batch(RESET_SEEDED)
        } else {
            self.batch(RESET)
        }
    }

    fn advance(
        &mut self,
        actions: &[NativeAction],
        active_mask: Option<&[u8]>,
        next_seeds: Option<&[u64]>,
        rewards: usize,
        dones: usize,
    ) -> Result<(), RlError> {
        let n = self.num_envs();
        if actions.len() != n
            || rewards != n
            || dones != n
            || active_mask.is_some_and(|m| m.len() != n || m.iter().any(|&x| x > 1))
            || next_seeds.is_some_and(|s| s.len() != n)
        {
            return Err(RlError::Pool("step buffer length or mask mismatch".into()));
        }
        self.validate_locked_seeds(next_seeds, active_mask)?;
        let (masks, _) = self.mask_flat().as_chunks::<NATIVE_V1_FLAT_MASK_DIM>();
        for (i, (&a, mask)) in actions.iter().zip(masks).enumerate() {
            if active_mask.is_some_and(|m| m[i] == 0) {
                continue;
            }
            if !action_legal(a, mask) {
                return Err(RlError::InvalidArg(format!(
                    "illegal action at environment {i}"
                )));
            }
        }
        // No input write, command or sequence change until every active row is valid.
        self.map
            .inputs(&self.layout.actions)
            .copy_from_slice(actions);
        if let Some(m) = active_mask {
            self.map.inputs(&self.layout.reset_mask).copy_from_slice(m);
            self.batch(STEP_MASKED)
        } else if let Some(s) = next_seeds {
            self.map.inputs(&self.layout.reset_seeds).copy_from_slice(s);
            self.batch(STEP_SEEDED)
        } else {
            self.batch(STEP)
        }
    }

    pub fn step(
        &mut self,
        actions: &[NativeAction],
        rewards: &mut [f32],
        dones: &mut [u8],
    ) -> Result<(), RlError> {
        self.advance(actions, None, None, rewards.len(), dones.len())?;
        rewards.copy_from_slice(self.map.read(&self.layout.rewards));
        dones.copy_from_slice(self.map.read(&self.layout.dones));
        Ok(())
    }

    pub fn step_into_uninit(
        &mut self,
        actions: &[NativeAction],
        rewards: &mut [MaybeUninit<f32>],
        dones: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        self.step_with_next_seeds_into_uninit(actions, None, rewards, dones)
    }

    pub fn step_with_next_seeds_into_uninit(
        &mut self,
        actions: &[NativeAction],
        next_seeds: Option<&[u64]>,
        rewards: &mut [MaybeUninit<f32>],
        dones: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        self.advance(actions, None, next_seeds, rewards.len(), dones.len())?;
        for (out, &v) in rewards.iter_mut().zip(self.map.read(&self.layout.rewards)) {
            out.write(v);
        }
        for (out, &v) in dones.iter_mut().zip(self.map.read(&self.layout.dones)) {
            out.write(v);
        }
        Ok(())
    }

    pub fn step_masked_into_uninit(
        &mut self,
        actions: &[NativeAction],
        active_mask: &[u8],
        rewards: &mut [MaybeUninit<f32>],
        dones: &mut [MaybeUninit<u8>],
    ) -> Result<(), RlError> {
        self.advance(actions, Some(active_mask), None, rewards.len(), dones.len())?;
        for (out, &v) in rewards.iter_mut().zip(self.map.read(&self.layout.rewards)) {
            out.write(v);
        }
        for (out, &v) in dones.iter_mut().zip(self.map.read(&self.layout.dones)) {
            out.write(v);
        }
        Ok(())
    }

    fn batch(&mut self, op: u32) -> Result<(), RlError> {
        if self.workers.is_empty() {
            return Err(RlError::Pool(
                "worker pool is closed after an IPC failure".into(),
            ));
        }
        self.sequence = self.sequence.wrapping_add(1);
        let command = frame(op, self.sequence);
        let sent = self
            .workers
            .iter_mut()
            .zip(self.map.read(&self.layout.controls))
            .try_for_each(|(child, ctrl)| {
                ctrl.requested.store(self.sequence, Ordering::Release);
                send_command(child.stdin.as_mut().unwrap(), &command).map_err(ipc)
            });
        let result = sent.and_then(|_| self.wait_for_acks(op, Duration::from_secs(60)));
        if result.is_err() {
            self.reap(false);
        }
        result
    }

    fn wait_for_acks(&mut self, op: u32, timeout: Duration) -> Result<(), RlError> {
        self.pollfds.clear();
        self.pollfds
            .extend(self.workers.iter().map(|child| libc::pollfd {
                fd: child.stdout.as_ref().unwrap().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            }));
        let deadline = Instant::now() + timeout;
        let mut pending = self.pollfds.len();
        while pending != 0 {
            let remaining = deadline.saturating_duration_since(Instant::now());
            // SAFETY: these descriptors remain owned by self.workers for the
            // duration of poll. A negative fd skips an already completed child.
            let ready = unsafe {
                libc::poll(
                    self.pollfds.as_mut_ptr(),
                    self.pollfds.len() as libc::nfds_t,
                    remaining.as_millis().min(i32::MAX as u128) as i32,
                )
            };
            if ready == -1 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(ipc(e));
            }
            if ready == 0 {
                return Err(RlError::Pool(format!(
                    "timeout waiting for {pending} workers"
                )));
            }
            for (i, fd) in self.pollfds.iter_mut().enumerate() {
                if fd.fd < 0 || fd.revents == 0 {
                    continue;
                }
                let mut ack = [0; 8];
                let out = self.workers[i].stdout.as_mut().unwrap();
                let received = match out.read(&mut ack) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    result => result.map_err(ipc)?,
                };
                if received != 8
                    || ack != frame(op, self.sequence)
                    || self.map.read(&self.layout.controls)[i]
                        .completed
                        .load(Ordering::Acquire)
                        != self.sequence
                {
                    return Err(RlError::Pool(format!(
                        "worker {i} exited or sent an invalid acknowledgement"
                    )));
                }
                fd.fd = -1;
                pending -= 1;
            }
        }
        Ok(())
    }

    fn reap(&mut self, graceful: bool) {
        if graceful {
            for child in &mut self.workers {
                if let Some(mut input) = child.stdin.take() {
                    // An already closed pipe is also a shutdown signal.
                    let _ = send_command(&mut input, &frame(SHUTDOWN, 0));
                }
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            while !self.workers.is_empty() && Instant::now() < deadline {
                self.workers
                    .retain_mut(|child| !matches!(child.try_wait(), Ok(Some(_))));
                if !self.workers.is_empty() {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        }
        for child in &mut self.workers {
            let _ = child.kill();
        }
        for mut child in self.workers.drain(..) {
            if let Err(e) = child.wait() {
                eprintln!("dst-rl: worker wait failed: {e}");
            }
        }
    }
}

impl Drop for MpSimPool {
    fn drop(&mut self) {
        self.reap(true);
    }
}

fn ack_pipe() -> Result<File, RlError> {
    // Keep a private copy of the stdout pipe and route any Lua/native stdout
    // (including panic diagnostics) to the inherited stderr before VM boot.
    let fd = unsafe { libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
    if fd < 0 {
        return Err(ipc(io::Error::last_os_error()));
    }
    // SAFETY: fd is a fresh descriptor owned only by this File.
    let pipe = unsafe { File::from_raw_fd(fd) };
    if unsafe { libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) } < 0 {
        return Err(ipc(io::Error::last_os_error()));
    }
    Ok(pipe)
}

/// Private entry point for the dst-rl-worker executable.
#[doc(hidden)]
pub fn worker_main() -> std::process::ExitCode {
    // Report a failure before closing the ack pipe. The parent reaps all
    // workers immediately on EOF, so printing after close can lose the error.
    let mut pipe = ack_pipe();
    let result = match &mut pipe {
        Ok(out) => worker_loop(out),
        Err(e) => {
            eprintln!("dst-rl-worker: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Err(error) = result {
        eprintln!("dst-rl-worker: {error}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

fn worker_loop(out: &mut File) -> Result<(), RlError> {
    // Command pipe EOF follows process lifetime. Linux PDEATHSIG would
    // kill workers when just the thread that created the pool exits.
    let args: Vec<_> = env::args_os().skip(1).collect();
    let usage = || RlError::Pool("expected a launch from MpSimPool".into());
    let [parent, index, shm_file, scripts_file, config] = args.as_slice() else {
        return Err(usage());
    };
    let parent: libc::pid_t = parent
        .to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(usage)?;
    if parent <= 0 || unsafe { libc::getppid() } != parent {
        return Err(usage());
    }
    let index: usize = index
        .to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(usage)?;
    let options: PoolOptions = serde_json::from_slice(config.as_bytes())?;
    let layout = Layout::new(&options)?;
    let n = layout.actions.count;
    let workers = layout.controls.count;
    if index >= workers {
        return Err(usage());
    }
    let start = n * index / workers;
    let end = n * (index + 1) / workers;
    let mut map = attach(Path::new(shm_file), true, Some(layout.bytes))?;
    let scripts = SharedScripts(attach(Path::new(scripts_file), false, None)?);
    let scripts =
        ScriptsArchive::from_shared_bytes(scripts).map_err(|e| RlError::Sim(e.to_string()))?;
    let assets = RealLuaAssets::new(options, Arc::new(scripts))?;
    let mut envs = Vec::with_capacity(end - start);
    for i in start..end {
        let instance = RealLuaEnv::new(assets.clone(), i)?;
        layout.encode(&mut map, i, &instance)?;
        envs.push(instance);
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        // Return freed zip-decompression and boot heap arenas to the OS before training
        // so WSL2 does not retain hundreds of MiB of transient startup RSS per worker.
        libc::malloc_trim(0);
    }
    let mut seq = 1u32;
    map.read(&layout.controls)[index]
        .completed
        .store(seq, Ordering::Release);
    out.write_all(&frame(READY, seq)).map_err(ipc)?;

    let mut input = io::stdin().lock();
    let mut command = [0; 8];
    loop {
        match input.read_exact(&mut command) {
            Ok(()) => (),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(ipc(e)),
        }
        if command == frame(SHUTDOWN, 0) {
            return Ok(());
        }
        seq = seq.wrapping_add(1);
        let op = u64::from_le_bytes(command) as u32;
        if !matches!(op, STEP | STEP_MASKED | STEP_SEEDED | RESET | RESET_SEEDED)
            || command != frame(op, seq)
            || map.read(&layout.controls)[index]
                .requested
                .load(Ordering::Acquire)
                != seq
        {
            return Err(RlError::Pool("invalid or out-of-order command".into()));
        }
        for (i, instance) in (start..end).zip(&mut envs) {
            if op == STEP || op == STEP_SEEDED {
                let action = map.read(&layout.actions)[i];
                let next_seed = (op == STEP_SEEDED).then(|| map.read(&layout.reset_seeds)[i]);
                let (reward, done) = instance
                    .step_with_next_seed(action, next_seed)
                    .map_err(|e| RlError::Sim(format!("environment {i}, batch {seq}: {e}")))?;
                // SAFETY: as for Layout::encode, each child owns only its rows.
                unsafe {
                    layout.rewards.row_mut(map.ptr, i, 1)[0] = reward;
                    layout.dones.row_mut(map.ptr, i, 1)[0] = u8::from(done);
                }
            } else if op == STEP_MASKED {
                if map.read(&layout.reset_mask)[i] == 0 {
                    unsafe {
                        layout.rewards.row_mut(map.ptr, i, 1)[0] = 0.0;
                        layout.dones.row_mut(map.ptr, i, 1)[0] = 0;
                        layout.outcomes.row_mut(map.ptr, i, 1)[0] = 0;
                        layout.step_damage.row_mut(map.ptr, i, 1)[0] = 0.0;
                        layout.step_charlie_hits.row_mut(map.ptr, i, 1)[0] = 0;
                    }
                    continue;
                }
                let action = map.read(&layout.actions)[i];
                let (reward, done) = instance
                    .step(action)
                    .map_err(|e| RlError::Sim(format!("environment {i}, batch {seq}: {e}")))?;
                unsafe {
                    layout.rewards.row_mut(map.ptr, i, 1)[0] = reward;
                    layout.dones.row_mut(map.ptr, i, 1)[0] = u8::from(done);
                }
            } else if map.read(&layout.reset_mask)[i] != 0 {
                let seed = (op == RESET_SEEDED).then(|| map.read(&layout.reset_seeds)[i]);
                instance.reset(seed)?;
            } else {
                continue;
            }
            layout.encode(&mut map, i, instance)?;
        }
        map.read(&layout.controls)[index]
            .completed
            .store(seq, Ordering::Release);
        out.write_all(&command).map_err(ipc)?;
    }
}
