use std::fs::File;
use std::io::{Cursor as IoCursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use dst_core::Vec3;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use zip::ZipArchive;

use crate::error::AnimError;
use crate::facing::{BillboardBasis, Facing, ART_PIXELS_PER_WORLD_UNIT};
use crate::parser::{
    parse_anim_bin_meta, parse_anim_bin_symbols, parse_build_bin_symbols, ParsedAnimMeta,
    ParsedBuildSymbols, SymbolTransform, MAX_ANIM_BIN_BYTES, MAX_BUILD_BIN_BYTES,
};

/// Sentinel value indicating no frame bounding boxes were stored for a clip.
const NO_BB_OFFSET: u32 = u32::MAX;

/// Safety cap for a single nested `.zip` archive extracted from `anim_dynamic.zip`.
pub const MAX_INNER_ZIP_BYTES: usize = 64 * 1024 * 1024;
/// Default aggregate decompressed byte budget across a full `load_from_dst_data_dir` scan
/// (2 GiB: >3x headroom over the full build-768999 archive set while stopping zip bombs).
pub const MAX_AGGREGATE_DECOMPRESSED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Safety cap on entry count inside any single animation ZIP archive.
pub const MAX_ZIP_ENTRIES: usize = 16_384;
/// Maximum initial pre-allocation from untrusted ZIP header `size()`.
const MAX_INITIAL_READ_CAP: usize = 256 * 1024;

/// Compact per-(bank, anim, facing) clip timing metadata (16 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipMeta {
    pub facing_mask: u8,
    pub num_frames: u32,
    /// Native FPS from `anim.bin` (usually 30.0, but 88 clips use 12/24/25/27 fps).
    pub frame_rate: f32,
    /// Start index in `AnimCatalog::frame_bbs` (or `u32::MAX` when BBs are not loaded).
    pub bb_offset: u32,
}

impl ClipMeta {
    /// Returns `true` when the clip has a strictly positive, finite playback duration
    /// (`num_frames > 0`, finite positive `frame_rate`, and finite positive `num_frames / frame_rate`).
    #[inline]
    pub fn has_valid_duration(&self) -> bool {
        if self.num_frames == 0 || !self.frame_rate.is_finite() || self.frame_rate <= 0.0 {
            return false;
        }
        let secs = (self.num_frames as f32) / self.frame_rate;
        secs.is_finite() && secs > 0.0
    }

    /// Nominal unscaled duration in seconds (`num_frames / frame_rate`), or `0.0` if invalid.
    #[inline]
    pub fn length_secs(&self) -> f32 {
        if self.num_frames == 0 || !self.frame_rate.is_finite() || self.frame_rate <= 0.0 {
            return 0.0;
        }
        let secs = (self.num_frames as f32) / self.frame_rate;
        if secs.is_finite() && secs > 0.0 {
            secs
        } else {
            0.0
        }
    }
}

/// Summary metrics for an `AnimCatalog` load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogStats {
    pub anim_dir_zips: usize,
    pub anim_dynamic_zips: usize,
    pub anim_bins_loaded: usize,
    pub build_bins_loaded: usize,
    pub total_clips: usize,
    pub total_frames: u64,
    pub total_events: u64,
    pub total_elements_skipped: u64,
    pub total_build_frames: u64,
    pub distinct_banks: usize,
    pub distinct_builds: usize,
    pub frame_bbs_loaded: usize,
    pub decompressed_bytes: u64,
}

#[derive(Clone, Debug)]
enum ArchiveSource {
    ZipFile(PathBuf),
    NestedZip { bundle: PathBuf, inner: String },
    Memory(Arc<[u8]>),
}

#[derive(Clone, Debug)]
struct ClipSymbolFrames {
    facing_mask: u8,
    frames: Vec<Vec<SymbolTransform>>,
}

#[derive(Debug, Default)]
struct BankSymbolCache {
    /// anim_hash -> facing variants -> frames -> elements
    clips: FxHashMap<u32, SmallVec<[ClipSymbolFrames; 3]>>,
}

/// Immutable, `Arc`-shareable catalog of all DST animation clip timings, optional per-frame
/// visual bounding boxes, build symbol sets, and lazy per-bank symbol transform caches.
pub struct AnimCatalog {
    /// `(bank_hash, anim_hash)` -> facing variants (typically 1..3 entries).
    clips: FxHashMap<(u32, u32), SmallVec<[ClipMeta; 3]>>,
    bank_names: FxHashMap<u32, String>,
    anim_names: FxHashMap<u32, String>,
    build_names: FxHashMap<u32, String>,
    frame_bbs: Vec<[f32; 4]>,
    /// `build_hash` -> sorted, deduplicated `symbol_hash` list (for `BuildHasSymbol`).
    build_symbols: FxHashMap<u32, Vec<u32>>,
    /// `bank_hash` -> archive sources containing `anim.bin` for lazy `GetSymbolPosition` load.
    bank_sources: FxHashMap<u32, Vec<ArchiveSource>>,
    symbol_cache: RwLock<FxHashMap<u32, Arc<BankSymbolCache>>>,
    stats: CatalogStats,
}

impl std::fmt::Debug for AnimCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnimCatalog")
            .field("stats", &self.stats)
            .finish()
    }
}

struct ZipParseOutput {
    source: ArchiveSource,
    anim: Option<ParsedAnimMeta>,
    build: Option<ParsedBuildSymbols>,
}

pub(crate) fn read_zip_entry_bounded<R: Read>(
    mut reader: R,
    context: &str,
    path: &Path,
    declared_size: u64,
    entry_limit: usize,
    budget: Option<(&AtomicU64, u64)>,
) -> Result<Vec<u8>, AnimError> {
    let initial_cap = (declared_size.min(entry_limit as u64) as usize).min(MAX_INITIAL_READ_CAP);
    let mut buf = Vec::new();
    buf.try_reserve(initial_cap)
        .map_err(|_| AnimError::AllocationFailed {
            kind: "zip_entry",
            field: "initial_read_buf",
            count: initial_cap,
        })?;
    let mut chunk = [0u8; 32 * 1024];
    loop {
        let n = reader.read(&mut chunk).map_err(|source| AnimError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        if buf.len().saturating_add(n) > entry_limit {
            return Err(AnimError::DecompressionLimitExceeded {
                context: context.to_owned(),
                limit: entry_limit as u64,
            });
        }
        if let Some((counter, agg_limit)) = budget {
            let prev = counter.fetch_add(n as u64, Ordering::Relaxed);
            if prev.saturating_add(n as u64) > agg_limit {
                return Err(AnimError::AggregateBudgetExceeded {
                    context: context.to_owned(),
                    limit: agg_limit,
                });
            }
        }
        buf.try_reserve(n)
            .map_err(|_| AnimError::AllocationFailed {
                kind: "zip_entry",
                field: "read_buf",
                count: buf.len().saturating_add(n),
            })?;
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(buf)
}

fn parse_zip_reader<R: Read + std::io::Seek>(
    mut archive: ZipArchive<R>,
    context: &str,
    path: &Path,
    load_frame_bbs: bool,
    budget: Option<(&AtomicU64, u64)>,
) -> Result<(Option<ParsedAnimMeta>, Option<ParsedBuildSymbols>), AnimError> {
    if archive.len() > MAX_ZIP_ENTRIES {
        return Err(AnimError::LimitExceeded {
            kind: "zip",
            field: "entry_count",
            value: archive.len() as u64,
            limit: MAX_ZIP_ENTRIES as u64,
        });
    }
    let mut anim_meta = None;
    let mut build_syms = None;

    if let Ok(entry) = archive.by_name("anim.bin") {
        let declared = entry.size();
        let entry_ctx = format!("{context}:anim.bin");
        let buf = read_zip_entry_bounded(
            entry,
            &entry_ctx,
            path,
            declared,
            MAX_ANIM_BIN_BYTES,
            budget,
        )?;
        anim_meta = Some(parse_anim_bin_meta(&buf, load_frame_bbs)?);
    }

    if let Ok(entry) = archive.by_name("build.bin") {
        let declared = entry.size();
        let entry_ctx = format!("{context}:build.bin");
        let buf = read_zip_entry_bounded(
            entry,
            &entry_ctx,
            path,
            declared,
            MAX_BUILD_BIN_BYTES,
            budget,
        )?;
        build_syms = Some(parse_build_bin_symbols(&buf)?);
    }

    Ok((anim_meta, build_syms))
}

fn parse_zip_file(
    path: &Path,
    load_frame_bbs: bool,
    budget: (&AtomicU64, u64),
) -> Result<ZipParseOutput, AnimError> {
    let file = File::open(path).map_err(|source| AnimError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let context = path.display().to_string();
    let archive = ZipArchive::new(file).map_err(|source| AnimError::Zip {
        context: context.clone(),
        source,
    })?;
    let (anim, build) = parse_zip_reader(archive, &context, path, load_frame_bbs, Some(budget))?;
    Ok(ZipParseOutput {
        source: ArchiveSource::ZipFile(path.to_path_buf()),
        anim,
        build,
    })
}

fn parse_nested_zip_bytes(
    bundle: &Path,
    inner: String,
    bytes: &[u8],
    load_frame_bbs: bool,
    budget: (&AtomicU64, u64),
) -> Result<ZipParseOutput, AnimError> {
    let context = format!("{}:{inner}", bundle.display());
    let archive = ZipArchive::new(IoCursor::new(bytes)).map_err(|source| AnimError::Zip {
        context: context.clone(),
        source,
    })?;
    let (anim, build) =
        parse_zip_reader(archive, &context, bundle, load_frame_bbs, Some(budget))?;
    Ok(ZipParseOutput {
        source: ArchiveSource::NestedZip {
            bundle: bundle.to_path_buf(),
            inner,
        },
        anim,
        build,
    })
}

impl Default for AnimCatalog {
    fn default() -> Self {
        Self::empty()
    }
}

impl AnimCatalog {
    /// Creates an empty catalog (useful for unit tests using `insert_anim_bin` / `insert_build_bin`).
    pub fn empty() -> Self {
        Self {
            clips: FxHashMap::default(),
            bank_names: FxHashMap::default(),
            anim_names: FxHashMap::default(),
            build_names: FxHashMap::default(),
            frame_bbs: Vec::new(),
            build_symbols: FxHashMap::default(),
            bank_sources: FxHashMap::default(),
            symbol_cache: RwLock::new(FxHashMap::default()),
            stats: CatalogStats::default(),
        }
    }

    /// Loads all `anim.bin` v4 and `build.bin` v6 metadata from an installed DST `data/`
    /// directory (`<data_dir>/anim/*.zip` and `<data_dir>/databundles/anim_dynamic.zip` if present).
    ///
    /// Skips all 40-byte element arrays and 24-byte vertex buffers during bulk load (~0.8 MiB
    /// core timing catalog + ~8.8 MiB optional frame BBs across the entire game), while indexing
    /// archive paths for lazy per-bank `symbol_transform` decoding.
    pub fn load_from_dst_data_dir(
        data_dir: &Path,
        load_frame_bbs: bool,
    ) -> Result<Self, AnimError> {
        Self::load_from_dst_data_dir_with_budget(
            data_dir,
            load_frame_bbs,
            MAX_AGGREGATE_DECOMPRESSED_BYTES,
        )
    }

    /// Loads all `anim.bin` v4 and `build.bin` v6 metadata from `data_dir` while enforcing an
    /// explicit aggregate decompressed byte budget across both static and nested archives.
    pub fn load_from_dst_data_dir_with_budget(
        data_dir: &Path,
        load_frame_bbs: bool,
        max_aggregate_bytes: u64,
    ) -> Result<Self, AnimError> {
        let mut catalog = Self::empty();
        let budget_used = AtomicU64::new(0);
        let budget = (&budget_used, max_aggregate_bytes);

        // 1. Collect and sort `data/anim/*.zip` for deterministic merge order.
        let anim_dir = data_dir.join("anim");
        let mut zip_paths: Vec<PathBuf> = Vec::new();
        if anim_dir.is_dir() {
            let rd = std::fs::read_dir(&anim_dir).map_err(|source| AnimError::Io {
                path: anim_dir.clone(),
                source,
            })?;
            for entry in rd {
                let entry = entry.map_err(|source| AnimError::Io {
                    path: anim_dir.clone(),
                    source,
                })?;
                let p = entry.path();
                if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")) {
                    zip_paths.push(p);
                }
            }
            zip_paths.sort();
        }
        catalog.stats.anim_dir_zips = zip_paths.len();

        #[cfg(feature = "parallel")]
        let static_results: Vec<ZipParseOutput> = {
            use rayon::prelude::*;
            zip_paths
                .par_iter()
                .map(|p| parse_zip_file(p, load_frame_bbs, budget))
                .collect::<Result<Vec<_>, _>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let static_results: Vec<ZipParseOutput> = zip_paths
            .iter()
            .map(|p| parse_zip_file(p, load_frame_bbs, budget))
            .collect::<Result<Vec<_>, _>>()?;

        for item in static_results {
            catalog.merge_zip_output(item);
        }

        // 2. Load nested `.zip` archives inside `data/databundles/anim_dynamic.zip` if present.
        let dyn_bundle = data_dir.join("databundles").join("anim_dynamic.zip");
        if dyn_bundle.is_file() {
            let file = File::open(&dyn_bundle).map_err(|source| AnimError::Io {
                path: dyn_bundle.clone(),
                source,
            })?;
            let context = dyn_bundle.display().to_string();
            let mut outer = ZipArchive::new(file).map_err(|source| AnimError::Zip {
                context: context.clone(),
                source,
            })?;
            if outer.len() > MAX_ZIP_ENTRIES {
                return Err(AnimError::LimitExceeded {
                    kind: "zip",
                    field: "entry_count",
                    value: outer.len() as u64,
                    limit: MAX_ZIP_ENTRIES as u64,
                });
            }

            let mut inner_names: Vec<String> = (0..outer.len())
                .filter_map(|i| outer.name_for_index(i).map(str::to_owned))
                .filter(|n| n.ends_with(".zip"))
                .collect();
            inner_names.sort();
            catalog.stats.anim_dynamic_zips = inner_names.len();

            // Stream inner zip archives in small bounded chunks so workers (which run with
            // RAYON_NUM_THREADS=1) never buffer the entire decompressed anim_dynamic.zip in RAM.
            #[cfg(feature = "parallel")]
            let chunk_size = rayon::current_num_threads().clamp(1, 16);
            #[cfg(not(feature = "parallel"))]
            let chunk_size = 1usize;

            let mut chunk: Vec<(String, Vec<u8>)> = Vec::with_capacity(chunk_size);
            for batch in inner_names.chunks(chunk_size) {
                chunk.clear();
                for inner_name in batch {
                    let inner_ctx = format!("{context}:{inner_name}");
                    let entry = outer.by_name(inner_name).map_err(|source| AnimError::Zip {
                        context: inner_ctx.clone(),
                        source,
                    })?;
                    let declared = entry.size();
                    let buf = read_zip_entry_bounded(
                        entry,
                        &inner_ctx,
                        &dyn_bundle,
                        declared,
                        MAX_INNER_ZIP_BYTES,
                        Some(budget),
                    )?;
                    chunk.push((inner_name.clone(), buf));
                }

                #[cfg(feature = "parallel")]
                let dyn_results: Vec<ZipParseOutput> = if chunk.len() > 1 {
                    use rayon::prelude::*;
                    chunk
                        .par_drain(..)
                        .map(|(inner, buf)| {
                            parse_nested_zip_bytes(&dyn_bundle, inner, &buf, load_frame_bbs, budget)
                        })
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    chunk
                        .drain(..)
                        .map(|(inner, buf)| {
                            parse_nested_zip_bytes(&dyn_bundle, inner, &buf, load_frame_bbs, budget)
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                #[cfg(not(feature = "parallel"))]
                let dyn_results: Vec<ZipParseOutput> = chunk
                    .drain(..)
                    .map(|(inner, buf)| {
                        parse_nested_zip_bytes(&dyn_bundle, inner, &buf, load_frame_bbs, budget)
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                for item in dyn_results {
                    catalog.merge_zip_output(item);
                }
            }
        }

        catalog.stats.distinct_banks = catalog.bank_names.len();
        catalog.stats.distinct_builds = catalog.build_symbols.len();
        catalog.stats.frame_bbs_loaded = catalog.frame_bbs.len();
        catalog.stats.decompressed_bytes = budget_used.load(Ordering::Relaxed);
        Ok(catalog)
    }

    /// Parses raw `anim.bin` v4 bytes in memory and merges them into the catalog.
    /// Retains an in-memory buffer so lazy `symbol_transform` queries also work in tests.
    pub fn insert_anim_bin(&mut self, bytes: &[u8]) -> Result<(), AnimError> {
        let parsed = parse_anim_bin_meta(bytes, true)?;
        let src = ArchiveSource::Memory(Arc::from(bytes));
        self.merge_anim_meta(parsed, src);
        self.stats.distinct_banks = self.bank_names.len();
        self.stats.frame_bbs_loaded = self.frame_bbs.len();
        Ok(())
    }

    /// Parses raw `build.bin` v6 bytes in memory and merges its symbol set into the catalog.
    pub fn insert_build_bin(&mut self, bytes: &[u8]) -> Result<(), AnimError> {
        let parsed = parse_build_bin_symbols(bytes)?;
        self.merge_build_symbols(parsed);
        self.stats.distinct_builds = self.build_symbols.len();
        Ok(())
    }

    fn merge_zip_output(&mut self, item: ZipParseOutput) {
        if let Some(anim) = item.anim {
            self.merge_anim_meta(anim, item.source);
        }
        if let Some(build) = item.build {
            self.merge_build_symbols(build);
        }
    }

    fn merge_anim_meta(&mut self, parsed: ParsedAnimMeta, source: ArchiveSource) {
        self.stats.anim_bins_loaded += 1;
        self.stats.total_clips += parsed.clips.len();
        self.stats.total_frames += parsed.total_frames as u64;
        self.stats.total_events += parsed.total_events as u64;
        self.stats.total_elements_skipped += parsed.total_elements as u64;

        let mut seen_banks_in_file: SmallVec<[u32; 4]> = SmallVec::new();
        for clip in parsed.clips {
            if !seen_banks_in_file.contains(&clip.bank_hash) {
                seen_banks_in_file.push(clip.bank_hash);
                self.bank_sources
                    .entry(clip.bank_hash)
                    .or_default()
                    .push(source.clone());
                if let Some(bname) = parsed.hashes.get(&clip.bank_hash) {
                    self.bank_names
                        .entry(clip.bank_hash)
                        .or_insert_with(|| bname.clone());
                } else {
                    self.bank_names
                        .entry(clip.bank_hash)
                        .or_insert_with(|| format!("0x{:08x}", clip.bank_hash));
                }
            }

            self.anim_names
                .entry(clip.anim_hash)
                .or_insert_with(|| clip.name.clone());

            let bb_offset = if !clip.frame_bbs.is_empty() {
                let start = self.frame_bbs.len() as u32;
                self.frame_bbs.extend_from_slice(&clip.frame_bbs);
                start
            } else {
                NO_BB_OFFSET
            };

            let meta = ClipMeta {
                facing_mask: clip.facing_mask,
                num_frames: clip.num_frames,
                frame_rate: clip.frame_rate,
                bb_offset,
            };

            let variants = self.clips.entry((clip.bank_hash, clip.anim_hash)).or_default();
            if let Some(existing) = variants.iter_mut().find(|c| c.facing_mask == meta.facing_mask) {
                *existing = meta;
            } else {
                variants.push(meta);
            }
        }
    }

    fn merge_build_symbols(&mut self, parsed: ParsedBuildSymbols) {
        self.stats.build_bins_loaded += 1;
        self.stats.total_build_frames += parsed.num_frames as u64;
        self.build_names
            .insert(parsed.build_hash, parsed.build_name);
        self.build_symbols
            .insert(parsed.build_hash, parsed.symbol_hashes);
    }

    /// Returns aggregate load statistics.
    #[inline]
    pub fn stats(&self) -> CatalogStats {
        self.stats
    }

    /// Resolves a playable clip by `(bank_hash, anim_hash, facing)`:
    /// 1. For directional facings (`0..8`), finds the first variant whose `facing_mask & facing.bit() != 0`.
    /// 2. For `Facing::None` (or fallback), prefers an omni (`0xff`) variant, then the first variant.
    /// 3. Rejects invalid/zero-duration clips (`num_frames == 0 || !frame_rate.is_finite() || frame_rate <= 0.0`)
    ///    as unresolved (`None`).
    pub fn resolve_clip(&self, bank_hash: u32, anim_hash: u32, facing: Facing) -> Option<&ClipMeta> {
        let variants = self.clips.get(&(bank_hash, anim_hash))?;
        let candidate = if facing != Facing::None {
            let bit = facing.bit();
            variants
                .iter()
                .find(|c| (c.facing_mask & bit) != 0)
                .or_else(|| variants.iter().find(|c| c.facing_mask == 0xff))
                .or_else(|| variants.first())
        } else {
            variants
                .iter()
                .find(|c| c.facing_mask == 0xff)
                .or_else(|| variants.first())
        }?;
        candidate.has_valid_duration().then_some(candidate)
    }

    /// Resolves a playable clip by `(bank_hash, anim_hash, facing)` or returns a structured
    /// [`AnimError::MissingClip`] with human-readable bank/anim names when known (including when
    /// a stored clip has zero/non-positive duration).
    pub fn require_clip(
        &self,
        bank_hash: u32,
        anim_hash: u32,
        facing: Facing,
        scenario: &'static str,
    ) -> Result<&ClipMeta, AnimError> {
        self.resolve_clip(bank_hash, anim_hash, facing)
            .ok_or_else(|| AnimError::MissingClip {
                bank_hash,
                bank_name: self.bank_name(bank_hash).map(str::to_owned),
                anim_hash,
                anim_name: self.anim_name(anim_hash).map(str::to_owned),
                facing,
                scenario,
            })
    }

    /// Returns raw `[bb_x, bb_y, bb_w, bb_h]` (in Flash art pixels) for a frame of `clip`, if BBs were loaded.
    pub fn frame_bb(&self, clip: &ClipMeta, frame: u32) -> Option<[f32; 4]> {
        if clip.bb_offset == NO_BB_OFFSET || clip.num_frames == 0 {
            return None;
        }
        let clamped = frame.min(clip.num_frames - 1) as usize;
        self.frame_bbs.get(clip.bb_offset as usize + clamped).copied()
    }

    /// Returns `[x1, y1, x2, y2]` in world units (`1 / 150.0` art-pixel scale, matching live
    /// `nullrenderer` `AnimState:GetVisualBB()` on `bishop` `atk2_pst`).
    pub fn visual_bb(
        &self,
        bank_hash: u32,
        anim_hash: u32,
        facing: Facing,
        frame: u32,
        scale: [f32; 3],
    ) -> Option<[f32; 4]> {
        let clip = self.resolve_clip(bank_hash, anim_hash, facing)?;
        let [cx, cy, w, h] = self.frame_bb(clip, frame)?;
        let inv = 1.0_f32 / ART_PIXELS_PER_WORLD_UNIT;
        let x1 = (cx - 0.5 * w) * inv * scale[0];
        let y1 = (cy - 0.5 * h) * inv * scale[1];
        let x2 = (cx + 0.5 * w) * inv * scale[0];
        let y2 = (cy + 0.5 * h) * inv * scale[1];
        Some([x1, y1, x2, y2])
    }

    /// Returns `true` if `build_hash` contains `symbol_hash` (from `build.bin` v6).
    pub fn build_has_symbol(&self, build_hash: u32, symbol_hash: u32) -> bool {
        self.build_symbols
            .get(&build_hash)
            .is_some_and(|syms| syms.binary_search(&symbol_hash).is_ok())
    }

    #[inline]
    pub fn bank_name(&self, bank_hash: u32) -> Option<&str> {
        self.bank_names.get(&bank_hash).map(String::as_str)
    }

    #[inline]
    pub fn anim_name(&self, anim_hash: u32) -> Option<&str> {
        self.anim_names.get(&anim_hash).map(String::as_str)
    }

    /// Resolves the lowercase clip name for `anim_hash` strictly within `bank_hash`.
    ///
    /// Returns `Some(name)` only when `(bank_hash, anim_hash)` exists in the loaded catalog
    /// (covering both `data/anim/*.zip` and nested archives inside `data/databundles/anim_dynamic.zip`),
    /// and `None` when the clip belongs only to a different bank or is unknown.
    #[inline]
    pub fn resolve_clip_name_in_bank(&self, bank_hash: u32, anim_hash: u32) -> Option<&str> {
        if !self.clips.contains_key(&(bank_hash, anim_hash)) {
            return None;
        }
        self.anim_names.get(&anim_hash).map(String::as_str)
    }

    #[inline]
    pub fn build_name(&self, build_hash: u32) -> Option<&str> {
        self.build_names.get(&build_hash).map(String::as_str)
    }

    /// Lazily parses 40-byte element transforms for `bank_hash` on first call and returns
    /// the matching `SymbolTransform`, surfacing any lazy I/O, ZIP, or parse failure distinctly
    /// from genuinely absent symbols (without poisoning the bank symbol cache on error).
    pub fn try_symbol_transform(
        &self,
        bank_hash: u32,
        anim_hash: u32,
        facing: Facing,
        frame: u32,
        symbol_hash: u32,
    ) -> Result<Option<SymbolTransform>, AnimError> {
        let Some(cache) = self.get_or_load_bank_symbols(bank_hash)? else {
            return Ok(None);
        };
        let Some(variants) = cache.clips.get(&anim_hash) else {
            return Ok(None);
        };
        let clip = if facing != Facing::None {
            let bit = facing.bit();
            variants
                .iter()
                .find(|c| (c.facing_mask & bit) != 0)
                .or_else(|| variants.iter().find(|c| c.facing_mask == 0xff))
                .or_else(|| variants.first())
        } else {
            variants
                .iter()
                .find(|c| c.facing_mask == 0xff)
                .or_else(|| variants.first())
        };
        let Some(clip) = clip else {
            return Ok(None);
        };
        if clip.frames.is_empty() {
            return Ok(None);
        }
        let clamped = (frame as usize).min(clip.frames.len() - 1);
        Ok(clip.frames[clamped]
            .iter()
            .find(|el| el.symbol_hash == symbol_hash)
            .copied())
    }

    /// Convenience wrapper over [`AnimCatalog::try_symbol_transform`] returning `None` on absent
    /// symbols or lazy load errors (never poisoning the cache on transient errors).
    pub fn symbol_transform(
        &self,
        bank_hash: u32,
        anim_hash: u32,
        facing: Facing,
        frame: u32,
        symbol_hash: u32,
    ) -> Option<SymbolTransform> {
        self.try_symbol_transform(bank_hash, anim_hash, facing, frame, symbol_hash)
            .ok()
            .flatten()
    }

    /// Strict variant of [`AnimCatalog::symbol_world_position`] surfacing lazy archive/parse errors.
    #[allow(clippy::too_many_arguments)]
    pub fn try_symbol_world_position(
        &self,
        bank_hash: u32,
        anim_hash: u32,
        facing: Facing,
        frame: u32,
        symbol_hash: u32,
        world_pos: Vec3,
        scale: [f32; 3],
        local_offset: Vec3,
        basis: &BillboardBasis,
    ) -> Result<Option<Vec3>, AnimError> {
        let Some(tf) =
            self.try_symbol_transform(bank_hash, anim_hash, facing, frame, symbol_hash)?
        else {
            return Ok(None);
        };
        Ok(Some(basis.project_symbol_position(
            tf.m_tx,
            tf.m_ty,
            facing,
            scale,
            local_offset,
            world_pos,
        )))
    }

    /// Computes world `(x, y, z)` for `AnimState:GetSymbolPosition(sym, ox, oy, oz)` using
    /// the live-verified `1 / 150.0` scale and `BillboardBasis`.
    #[allow(clippy::too_many_arguments)]
    pub fn symbol_world_position(
        &self,
        bank_hash: u32,
        anim_hash: u32,
        facing: Facing,
        frame: u32,
        symbol_hash: u32,
        world_pos: Vec3,
        scale: [f32; 3],
        local_offset: Vec3,
        basis: &BillboardBasis,
    ) -> Option<Vec3> {
        self.try_symbol_world_position(
            bank_hash,
            anim_hash,
            facing,
            frame,
            symbol_hash,
            world_pos,
            scale,
            local_offset,
            basis,
        )
        .ok()
        .flatten()
    }

    fn get_or_load_bank_symbols(&self, bank_hash: u32) -> Result<Option<Arc<BankSymbolCache>>, AnimError> {
        {
            let guard = self
                .symbol_cache
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(&bank_hash) {
                return Ok(Some(Arc::clone(existing)));
            }
        }

        let Some(sources) = self.bank_sources.get(&bank_hash) else {
            return Ok(None);
        };
        let mut cache = BankSymbolCache::default();
        for src in sources {
            let bytes = read_anim_bin_from_source(src)?;
            let parsed = parse_anim_bin_symbols(&bytes)?;
            for clip in parsed {
                if clip.bank_hash != bank_hash {
                    continue;
                }
                let entry = cache.clips.entry(clip.anim_hash).or_default();
                let item = ClipSymbolFrames {
                    facing_mask: clip.facing_mask,
                    frames: clip.frames,
                };
                if let Some(ex) = entry.iter_mut().find(|c| c.facing_mask == item.facing_mask) {
                    *ex = item;
                } else {
                    entry.push(item);
                }
            }
        }

        let arc = Arc::new(cache);
        let mut guard = self
            .symbol_cache
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(bank_hash, Arc::clone(&arc));
        Ok(Some(arc))
    }
}

fn read_anim_bin_from_source(src: &ArchiveSource) -> Result<Vec<u8>, AnimError> {
    match src {
        ArchiveSource::Memory(buf) => Ok(buf.to_vec()),
        ArchiveSource::ZipFile(path) => {
            let file = File::open(path).map_err(|source| AnimError::Io {
                path: path.clone(),
                source,
            })?;
            let context = path.display().to_string();
            let mut archive = ZipArchive::new(file).map_err(|source| AnimError::Zip {
                context: context.clone(),
                source,
            })?;
            if archive.len() > MAX_ZIP_ENTRIES {
                return Err(AnimError::LimitExceeded {
                    kind: "zip",
                    field: "entry_count",
                    value: archive.len() as u64,
                    limit: MAX_ZIP_ENTRIES as u64,
                });
            }
            let entry = archive.by_name("anim.bin").map_err(|source| AnimError::Zip {
                context: context.clone(),
                source,
            })?;
            let declared = entry.size();
            let entry_ctx = format!("{context}:anim.bin");
            read_zip_entry_bounded(entry, &entry_ctx, path, declared, MAX_ANIM_BIN_BYTES, None)
        }
        ArchiveSource::NestedZip { bundle, inner } => {
            let file = File::open(bundle).map_err(|source| AnimError::Io {
                path: bundle.clone(),
                source,
            })?;
            let context = format!("{}:{inner}", bundle.display());
            let mut outer = ZipArchive::new(file).map_err(|source| AnimError::Zip {
                context: context.clone(),
                source,
            })?;
            if outer.len() > MAX_ZIP_ENTRIES {
                return Err(AnimError::LimitExceeded {
                    kind: "zip",
                    field: "entry_count",
                    value: outer.len() as u64,
                    limit: MAX_ZIP_ENTRIES as u64,
                });
            }
            let inner_entry = outer.by_name(inner).map_err(|source| AnimError::Zip {
                context: context.clone(),
                source,
            })?;
            let inner_declared = inner_entry.size();
            let inner_bytes = read_zip_entry_bounded(
                inner_entry,
                &context,
                bundle,
                inner_declared,
                MAX_INNER_ZIP_BYTES,
                None,
            )?;
            let mut inner_zip = ZipArchive::new(IoCursor::new(inner_bytes)).map_err(|source| {
                AnimError::Zip {
                    context: context.clone(),
                    source,
                }
            })?;
            if inner_zip.len() > MAX_ZIP_ENTRIES {
                return Err(AnimError::LimitExceeded {
                    kind: "zip",
                    field: "entry_count",
                    value: inner_zip.len() as u64,
                    limit: MAX_ZIP_ENTRIES as u64,
                });
            }
            let anim_entry = inner_zip
                .by_name("anim.bin")
                .map_err(|source| AnimError::Zip {
                    context: context.clone(),
                    source,
                })?;
            let anim_declared = anim_entry.size();
            let anim_ctx = format!("{context}:anim.bin");
            read_zip_entry_bounded(
                anim_entry,
                &anim_ctx,
                bundle,
                anim_declared,
                MAX_ANIM_BIN_BYTES,
                None,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::{LittleEndian, WriteBytesExt};
    use dst_core::klei_hash;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::CompressionMethod;

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn build_single_clip_anim_bin(bank: &str, clip_name: &str) -> Vec<u8> {
        let bank_hash = klei_hash(bank);
        let mut out = Vec::new();
        out.extend_from_slice(b"ANIM");
        out.write_u32::<LittleEndian>(4).unwrap();
        out.write_u32::<LittleEndian>(0).unwrap(); // total_elements
        out.write_u32::<LittleEndian>(1).unwrap(); // total_frames
        out.write_u32::<LittleEndian>(0).unwrap(); // total_events
        out.write_u32::<LittleEndian>(1).unwrap(); // num_anims
        out.write_u32::<LittleEndian>(clip_name.len() as u32)
            .unwrap();
        out.extend_from_slice(clip_name.as_bytes());
        out.push(0xff); // omni facing
        out.write_u32::<LittleEndian>(bank_hash).unwrap();
        out.write_f32::<LittleEndian>(30.0).unwrap();
        out.write_u32::<LittleEndian>(1).unwrap(); // num_frames
        for _ in 0..4 {
            out.write_f32::<LittleEndian>(0.0).unwrap();
        }
        out.write_u32::<LittleEndian>(0).unwrap(); // num_events
        out.write_u32::<LittleEndian>(0).unwrap(); // num_elements
        out.write_u32::<LittleEndian>(1).unwrap(); // hash table entries
        out.write_u32::<LittleEndian>(bank_hash).unwrap();
        out.write_u32::<LittleEndian>(bank.len() as u32).unwrap();
        out.extend_from_slice(bank.as_bytes());
        out
    }

    fn make_zip_bytes(entry_name: &str, payload: &[u8]) -> Vec<u8> {
        let mut cursor = IoCursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            zw.start_file(entry_name, opts).unwrap();
            zw.write_all(payload).unwrap();
            zw.finish().unwrap();
        }
        cursor.into_inner()
    }

    #[test]
    fn resolve_clip_name_in_bank_enforces_bank_scope_and_includes_dynamic_bundle() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "dst_anim_bank_scope_f048_{}_{}",
            std::process::id(),
            stamp
        ));
        let _guard = TempDirGuard(root.clone());

        let anim_dir = root.join("anim");
        let bundles_dir = root.join("databundles");
        std::fs::create_dir_all(&anim_dir).unwrap();
        std::fs::create_dir_all(&bundles_dir).unwrap();

        let static_anim = build_single_clip_anim_bin("rook", "jump_atk_loop");
        let static_zip = make_zip_bytes("anim.bin", &static_anim);
        std::fs::write(anim_dir.join("rook_static.zip"), &static_zip).unwrap();

        let dyn_anim = build_single_clip_anim_bin("dyn_bank", "dyn_only_clip");
        let dyn_inner_zip = make_zip_bytes("anim.bin", &dyn_anim);
        let dyn_bundle_zip = make_zip_bytes("dyn_pack.zip", &dyn_inner_zip);
        std::fs::write(bundles_dir.join("anim_dynamic.zip"), &dyn_bundle_zip).unwrap();

        let cat = AnimCatalog::load_from_dst_data_dir(&root, false).unwrap();
        assert_eq!(cat.stats().anim_dir_zips, 1);
        assert_eq!(cat.stats().anim_dynamic_zips, 1);
        assert_eq!(cat.stats().anim_bins_loaded, 2);

        let rook_bank = klei_hash("rook");
        let dyn_bank = klei_hash("dyn_bank");
        let jump_hash = klei_hash("jump_atk_loop");
        let dyn_hash = klei_hash("dyn_only_clip");

        // In-bank resolution succeeds for both static `data/anim/*.zip` and nested `anim_dynamic.zip`.
        assert_eq!(
            cat.resolve_clip_name_in_bank(rook_bank, jump_hash),
            Some("jump_atk_loop")
        );
        assert_eq!(
            cat.resolve_clip_name_in_bank(dyn_bank, dyn_hash),
            Some("dyn_only_clip")
        );

        // Global anim_name still sees both clips, but bank-scoped lookup rejects cross-bank/unknown pairs.
        assert_eq!(cat.anim_name(dyn_hash), Some("dyn_only_clip"));
        assert_eq!(cat.resolve_clip_name_in_bank(rook_bank, dyn_hash), None);
        assert_eq!(cat.resolve_clip_name_in_bank(dyn_bank, jump_hash), None);
        assert_eq!(
            cat.resolve_clip_name_in_bank(klei_hash("missing_bank"), jump_hash),
            None
        );
        assert_eq!(
            cat.resolve_clip_name_in_bank(rook_bank, klei_hash("missing_clip")),
            None
        );
    }
}
