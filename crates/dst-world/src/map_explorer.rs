//! Compact per-player `MapExplorer` fog-of-war bitsets (~23 KB for 425×425) + incremental
//! dirty-revealed delta ring for MapUNet and `dst-replay`.

use byteorder::{ByteOrder, LittleEndian};
use dst_core::{Vec3, PLAYER_REVEAL_RADIUS, TILE_SCALE};

use crate::error::WorldError;
use crate::save_codec;
use crate::world_map::WorldMap;

/// Fog-of-war exploration tracker mirroring `player.player_classified.MapExplorer`.
#[derive(Clone, Debug)]
pub struct MapExplorer {
    pub width: u32,
    pub height: u32,
    pub seeable: Vec<u64>,
    pub visited: Vec<u64>,
    pub seeable_count: u32,
    pub enabled: bool,
    pub dirty_revealed: Vec<(u16, u16)>,
}

impl Default for MapExplorer {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl MapExplorer {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width as usize) * (height as usize);
        let words = n.div_ceil(64);
        Self {
            width,
            height,
            seeable: vec![0; words],
            visited: vec![0; words],
            seeable_count: 0,
            enabled: true,
            dirty_revealed: Vec::new(),
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let n = (width as usize) * (height as usize);
        let words = n.div_ceil(64);
        self.width = width;
        self.height = height;
        self.seeable = vec![0; words];
        self.visited = vec![0; words];
        self.seeable_count = 0;
        self.dirty_revealed.clear();
    }

    pub fn reset(&mut self) {
        self.seeable.fill(0);
        self.visited.fill(0);
        self.seeable_count = 0;
        self.dirty_revealed.clear();
    }

    pub fn enable_update(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    #[inline]
    fn idx(&self, tx: i32, ty: i32) -> Option<usize> {
        if tx < 0 || ty < 0 || (tx as u32) >= self.width || (ty as u32) >= self.height {
            return None;
        }
        Some((ty as usize) * (self.width as usize) + (tx as usize))
    }

    /// Marks tile `(tx, ty)` as seeable (returning `true` if newly revealed).
    #[inline]
    pub fn reveal_tile(&mut self, tx: i32, ty: i32) -> bool {
        let Some(idx) = self.idx(tx, ty) else {
            return false;
        };
        let word = &mut self.seeable[idx >> 6];
        let mask = 1u64 << (idx & 63);
        if (*word & mask) == 0 {
            *word |= mask;
            self.seeable_count += 1;
            self.dirty_revealed.push((tx as u16, ty as u16));
            true
        } else {
            false
        }
    }

    /// Marks tile `(tx, ty)` as physically visited (and seeable).
    #[inline]
    pub fn mark_visited(&mut self, tx: i32, ty: i32) {
        if let Some(idx) = self.idx(tx, ty) {
            self.visited[idx >> 6] |= 1u64 << (idx & 63);
            self.reveal_tile(tx, ty);
        }
    }

    /// Mirrors `MapExplorer:RevealArea(x, 0, z)` using `radius` (default `PLAYER_REVEAL_RADIUS = 30.0`).
    ///
    /// Computes tile bounds in `f64` clamped strictly to `[0, width - 1] × [0, height - 1]` so
    /// non-finite or extreme finite coordinates (e.g. `1e30`) can never overflow signed `i32`
    /// arithmetic (`F-002`).
    pub fn reveal_area(&mut self, map: &WorldMap, world_pos: Vec3, radius: f32) {
        if !self.enabled
            || self.width == 0
            || self.height == 0
            || !world_pos.x.is_finite()
            || !world_pos.z.is_finite()
        {
            return;
        }
        let r = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            PLAYER_REVEAL_RADIUS
        };
        let cx_f = (f64::from(world_pos.x) / f64::from(TILE_SCALE)
            + 0.5
            + f64::from(map.width) * 0.5)
            .floor();
        let cy_f = (f64::from(world_pos.z) / f64::from(TILE_SCALE)
            + 0.5
            + f64::from(map.height) * 0.5)
            .floor();
        let r_tiles = (f64::from(r) / f64::from(TILE_SCALE)).ceil();

        let w_max = (self.width - 1) as f64;
        let h_max = (self.height - 1) as f64;
        if cx_f >= 0.0 && cx_f <= w_max && cy_f >= 0.0 && cy_f <= h_max {
            self.mark_visited(cx_f as i32, cy_f as i32);
        }

        let min_x_f = (cx_f - r_tiles).max(0.0);
        let max_x_f = (cx_f + r_tiles).min(w_max);
        let min_y_f = (cy_f - r_tiles).max(0.0);
        let max_y_f = (cy_f + r_tiles).min(h_max);
        if min_x_f > max_x_f || min_y_f > max_y_f {
            return;
        }
        let min_x = min_x_f as i32;
        let max_x = max_x_f as i32;
        let min_y = min_y_f as i32;
        let max_y = max_y_f as i32;

        let r2 = f64::from(r) * f64::from(r);
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                let tc = map.tile_center(tx, ty);
                let dx = f64::from(tc.x) - f64::from(world_pos.x);
                let dz = f64::from(tc.z) - f64::from(world_pos.z);
                if dx * dx + dz * dz <= r2 {
                    self.reveal_tile(tx, ty);
                }
            }
        }
    }

    /// Mirrors `MapExplorer:IsTileSeeable(tx, ty)`.
    #[inline]
    pub fn is_tile_seeable(&self, tx: i32, ty: i32) -> bool {
        self.idx(tx, ty)
            .map(|idx| ((self.seeable[idx >> 6] >> (idx & 63)) & 1) != 0)
            .unwrap_or(false)
    }

    /// Mirrors `MapExplorer:IsTileVisited(tx, ty)`.
    #[inline]
    pub fn is_tile_visited(&self, tx: i32, ty: i32) -> bool {
        self.idx(tx, ty)
            .map(|idx| ((self.visited[idx >> 6] >> (idx & 63)) & 1) != 0)
            .unwrap_or(false)
    }

    /// Mirrors `player:CanSeePointOnMiniMap(x, 0, z)`.
    #[inline]
    pub fn is_point_seeable(&self, map: &WorldMap, world_pos: Vec3) -> bool {
        let (tx, ty) = map.point_to_tile_xy(world_pos.x, world_pos.z);
        self.is_tile_seeable(tx, ty)
    }

    #[inline]
    pub fn get_seeable_tile_count(&self) -> u32 {
        self.seeable_count
    }

    /// Drains newly revealed `(tx, ty)` coordinates since the previous call (for MapUNet & `dst-replay`).
    pub fn drain_dirty_revealed(&mut self, out: &mut Vec<(u16, u16)>) {
        out.append(&mut self.dirty_revealed);
    }

    /// Serializes the current `seeable` bitset into a Klei-zlib-wrapped blob (`MapExplorer:RecordMap`).
    pub fn record_map(&self) -> Result<Vec<u8>, WorldError> {
        let mut raw = Vec::with_capacity(8 + self.seeable.len() * 8);
        raw.extend_from_slice(&self.width.to_le_bytes());
        raw.extend_from_slice(&self.height.to_le_bytes());
        for &w in &self.seeable {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        save_codec::encode_klei_zlib(&raw)
    }

    /// Merges a recorded fog blob produced by [`Self::record_map`] (`MapExplorer:LearnRecordedMap`).
    pub fn learn_recorded_map(&mut self, blob: &[u8]) -> Result<bool, WorldError> {
        let raw = save_codec::decode_klei_zlib(blob)?;
        if raw.len() < 8 {
            return Ok(false);
        }
        let w = LittleEndian::read_u32(&raw[0..4]);
        let h = LittleEndian::read_u32(&raw[4..8]);
        if w != self.width || h != self.height {
            return Ok(false);
        }
        let words = self.seeable.len();
        if raw.len() < 8 + words * 8 {
            return Ok(false);
        }
        let mut any_new = false;
        let n = (self.width as usize) * (self.height as usize);
        for wi in 0..words {
            let incoming = LittleEndian::read_u64(&raw[8 + wi * 8..16 + wi * 8]);
            let added = incoming & !self.seeable[wi];
            if added != 0 {
                self.seeable[wi] |= added;
                any_new = true;
                let mut bits = added;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    let idx = (wi << 6) + b;
                    if idx < n {
                        let tx = (idx % self.width as usize) as u16;
                        let ty = (idx / self.width as usize) as u16;
                        self.seeable_count += 1;
                        self.dirty_revealed.push((tx, ty));
                    }
                    bits &= bits - 1;
                }
            }
        }
        Ok(any_new)
    }
}
