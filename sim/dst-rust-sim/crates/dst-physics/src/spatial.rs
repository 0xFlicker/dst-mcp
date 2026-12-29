//! Exact DST 3D Euclidean `SpatialIndex` implementing `TheSim:FindEntities`,
//! `FindEntities_Registered`, `RegisterFindTags`, `CountEntities`, and `FindFirstEntityWithTag`.
//!
//! Live build `768999` calibrated contracts (`docs/research/LIVE_DST_MEASUREMENTS.md` §4):
//! - **3D Euclidean distance** (`dx^2 + dy^2 + dz^2 <= r^2`), inclusive boundary, strictly origin-based.
//! - **Case-insensitive tags** via `dst_core::TagInterner` (`u128` hot bits + overflow).
//! - **`mustoneof = {}` (empty)** matches ALL (`has_oneof = false`); `cant` exclusion always wins.
//! - **Spatial-bucket move-recency tie-break**: moving an entity to a different cell and back places
//!   it at the tail of equal-distance ties (`[1,2,3,4,5,6] -> [1,3,4,5,6,2]`).
//! - **Immediate same-tick visibility** on `upsert`, `update_tags`, and `remove`.

use dst_core::{Guid, TagId, TagInterner, TagSet, Vec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Uniform 2D XZ grid cell width in world units (optimal for DST 4..32u query radii).
pub const SPATIAL_CELL_SIZE: f32 = 16.0;
const INV_CELL_SIZE: f32 = 1.0 / SPATIAL_CELL_SIZE;

/// Compiled tag predicate used by `FindEntities`, `CountEntities`, and `FindEntities_Registered`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagFilter {
    pub must_hot: u128,
    pub cant_hot: u128,
    pub oneof_hot: u128,
    pub must_overflow: Vec<TagId>,
    pub cant_overflow: Vec<TagId>,
    pub oneof_overflow: Vec<TagId>,
    /// `false` when `mustoneof` is `nil` OR empty `{}` -> matches ALL entities (live verified `#17`).
    pub has_oneof: bool,
}

impl TagFilter {
    pub const fn match_all() -> Self {
        Self {
            must_hot: 0,
            cant_hot: 0,
            oneof_hot: 0,
            must_overflow: Vec::new(),
            cant_overflow: Vec::new(),
            oneof_overflow: Vec::new(),
            has_oneof: false,
        }
    }

    /// Compiles `(must, cant, oneof)` slices of interned [`TagId`]s into a [`TagFilter`].
    pub fn from_tag_ids(must: &[TagId], cant: &[TagId], oneof: &[TagId]) -> Self {
        let mut f = Self::match_all();
        for &id in must {
            if let Some(m) = id.hot_mask() {
                f.must_hot |= m;
            } else if !f.must_overflow.contains(&id) {
                f.must_overflow.push(id);
            }
        }
        for &id in cant {
            if let Some(m) = id.hot_mask() {
                f.cant_hot |= m;
            } else if !f.cant_overflow.contains(&id) {
                f.cant_overflow.push(id);
            }
        }
        if !oneof.is_empty() {
            f.has_oneof = true;
            for &id in oneof {
                if let Some(m) = id.hot_mask() {
                    f.oneof_hot |= m;
                } else if !f.oneof_overflow.contains(&id) {
                    f.oneof_overflow.push(id);
                }
            }
        }
        f
    }

    /// Interns ASCII case-insensitive tag names and compiles a [`TagFilter`].
    pub fn from_names(
        interner: &mut TagInterner,
        must: &[&str],
        cant: &[&str],
        oneof: &[&str],
    ) -> Self {
        let m: Vec<TagId> = must.iter().map(|s| interner.intern(s)).collect();
        let c: Vec<TagId> = cant.iter().map(|s| interner.intern(s)).collect();
        let o: Vec<TagId> = oneof.iter().map(|s| interner.intern(s)).collect();
        Self::from_tag_ids(&m, &c, &o)
    }

    #[inline]
    pub fn matches(&self, tags: &TagSet) -> bool {
        tags.matches_filter(
            self.must_hot,
            self.cant_hot,
            self.oneof_hot,
            &self.must_overflow,
            &self.cant_overflow,
            &self.oneof_overflow,
            self.has_oneof,
        )
    }
}

#[derive(Clone, Debug)]
struct SpatialEntry {
    guid: Guid,
    pos: Vec3,
    tags: TagSet,
    cell: (i32, i32),
    /// Monotonic recency counter updated on insert and whenever the entity changes spatial buckets,
    /// matching live DST's bucket move-recency tie-breaking (`#17` §4).
    bucket_seq: u64,
    alive: bool,
}

#[inline]
fn cell_of(pos: Vec3) -> (i32, i32) {
    (
        (pos.x * INV_CELL_SIZE).floor() as i32,
        (pos.z * INV_CELL_SIZE).floor() as i32,
    )
}

/// Uniform-grid 3D Euclidean spatial index supporting O(1) incremental updates and `<1 us` queries.
#[derive(Clone, Debug, Default)]
pub struct SpatialIndex {
    entries: Vec<SpatialEntry>,
    free_slots: Vec<usize>,
    guid_to_slot: FxHashMap<Guid, usize>,
    cells: FxHashMap<(i32, i32), Vec<usize>>,
    registered_filters: Vec<Option<TagFilter>>,
    next_seq: u64,
    live_count: usize,
}

impl SpatialIndex {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Returns the indexed 3D world position for `guid`, if present.
    #[inline]
    pub fn get_position(&self, guid: Guid) -> Option<Vec3> {
        let &slot = self.guid_to_slot.get(&guid)?;
        let e = &self.entries[slot];
        e.alive.then_some(e.pos)
    }

    /// Inserts or updates `guid` with world position `pos` and `tags`.
    /// Immediately visible to subsequent same-tick spatial queries.
    pub fn upsert(&mut self, guid: Guid, pos: Vec3, tags: &TagSet) {
        let new_cell = cell_of(pos);
        if let Some(&slot) = self.guid_to_slot.get(&guid) {
            let old_cell = self.entries[slot].cell;
            self.entries[slot].pos = pos;
            self.entries[slot].tags = tags.clone();
            if old_cell != new_cell {
                self.remove_from_cell(old_cell, slot);
                self.next_seq += 1;
                self.entries[slot].cell = new_cell;
                self.entries[slot].bucket_seq = self.next_seq;
                self.cells.entry(new_cell).or_default().push(slot);
            }
            return;
        }

        self.next_seq += 1;
        let seq = self.next_seq;
        let entry = SpatialEntry {
            guid,
            pos,
            tags: tags.clone(),
            cell: new_cell,
            bucket_seq: seq,
            alive: true,
        };
        let slot = if let Some(s) = self.free_slots.pop() {
            self.entries[s] = entry;
            s
        } else {
            let s = self.entries.len();
            self.entries.push(entry);
            s
        };
        self.guid_to_slot.insert(guid, slot);
        self.cells.entry(new_cell).or_default().push(slot);
        self.live_count += 1;
    }

    /// Updates only the world position of an existing indexed entity (fast path for movement).
    pub fn update_position(&mut self, guid: Guid, pos: Vec3) {
        let Some(&slot) = self.guid_to_slot.get(&guid) else {
            return;
        };
        let old_cell = self.entries[slot].cell;
        let new_cell = cell_of(pos);
        self.entries[slot].pos = pos;
        if old_cell != new_cell {
            self.remove_from_cell(old_cell, slot);
            self.next_seq += 1;
            self.entries[slot].cell = new_cell;
            self.entries[slot].bucket_seq = self.next_seq;
            self.cells.entry(new_cell).or_default().push(slot);
        }
    }

    /// Updates the tag set of an existing indexed entity immediately.
    pub fn update_tags(&mut self, guid: Guid, tags: &TagSet) {
        if let Some(&slot) = self.guid_to_slot.get(&guid) {
            self.entries[slot].tags = tags.clone();
        }
    }

    /// Removes `guid` from the spatial index immediately (same-tick removal visibility).
    pub fn remove(&mut self, guid: Guid) {
        if let Some(slot) = self.guid_to_slot.remove(&guid) {
            let cell = self.entries[slot].cell;
            self.entries[slot].alive = false;
            self.remove_from_cell(cell, slot);
            self.free_slots.push(slot);
            self.live_count -= 1;
        }
    }

    #[inline]
    fn remove_from_cell(&mut self, cell: (i32, i32), slot: usize) {
        if let Some(bucket) = self.cells.get_mut(&cell) {
            if let Some(pos) = bucket.iter().position(|&s| s == slot) {
                // Preserve relative bucket order (shift left rather than swap_remove)
                // so exact-distance tie-breaking matches insertion/move recency!
                bucket.remove(pos);
            }
            if bucket.is_empty() {
                self.cells.remove(&cell);
            }
        }
    }

    /// Registers a permanent tag filter handle for `TheSim:RegisterFindTags` (1-based handle).
    pub fn register_filter(&mut self, filter: TagFilter) -> u32 {
        self.registered_filters.push(Some(filter));
        self.registered_filters.len() as u32
    }

    /// Unregisters a handle previously returned by [`Self::register_filter`] (`TheSim:UnregisterFindTags`).
    pub fn unregister_filter(&mut self, handle: u32) {
        if let Some(idx) = handle.checked_sub(1).map(|i| i as usize) {
            if let Some(slot) = self.registered_filters.get_mut(idx) {
                *slot = None;
            }
        }
    }

    /// Returns all entities within inclusive 3D Euclidean radius `radius` matching `filter`,
    /// sorted ascending by distance with bucket move-recency tie-breaking.
    pub fn find_entities(
        &self,
        center: Vec3,
        radius: f32,
        filter: &TagFilter,
        out: &mut Vec<Guid>,
    ) {
        out.clear();
        if radius < 0.0 || !radius.is_finite() || self.live_count == 0 {
            return;
        }
        let r2 = radius * radius;
        let min_cx = ((center.x - radius) * INV_CELL_SIZE).floor() as i32;
        let max_cx = ((center.x + radius) * INV_CELL_SIZE).floor() as i32;
        let min_cz = ((center.z - radius) * INV_CELL_SIZE).floor() as i32;
        let max_cz = ((center.z + radius) * INV_CELL_SIZE).floor() as i32;

        // Collect (dist_sq, bucket_seq, guid)
        let mut hits: Vec<(f32, u64, Guid)> = Vec::new();
        let span_cells = (max_cx as i64 - min_cx as i64 + 1)
            .saturating_mul(max_cz as i64 - min_cz as i64 + 1);

        if span_cells as usize > self.cells.len() * 2 + 16 {
            // Very large radius query: iterate populated cells directly instead of huge empty grid bounds
            for (&(cx, cz), bucket) in &self.cells {
                if cx < min_cx || cx > max_cx || cz < min_cz || cz > max_cz {
                    continue;
                }
                self.scan_bucket(bucket, center, r2, filter, &mut hits);
            }
        } else {
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    if let Some(bucket) = self.cells.get(&(cx, cz)) {
                        self.scan_bucket(bucket, center, r2, filter, &mut hits);
                    }
                }
            }
        }

        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out.reserve(hits.len());
        for (_, _, g) in hits {
            out.push(g);
        }
    }

    #[inline]
    fn scan_bucket(
        &self,
        bucket: &[usize],
        center: Vec3,
        r2: f32,
        filter: &TagFilter,
        hits: &mut Vec<(f32, u64, Guid)>,
    ) {
        for &slot in bucket {
            let e = &self.entries[slot];
            if !e.alive || !filter.matches(&e.tags) {
                continue;
            }
            let d2 = e.pos.dist_sq(center);
            if d2 <= r2 {
                hits.push((d2, e.bucket_seq, e.guid));
            }
        }
    }

    /// Executes `TheSim:FindEntities_Registered` using a handle returned by [`Self::register_filter`].
    pub fn find_entities_registered(
        &self,
        center: Vec3,
        radius: f32,
        handle: u32,
        out: &mut Vec<Guid>,
    ) {
        out.clear();
        let Some(idx) = handle.checked_sub(1).map(|i| i as usize) else {
            return;
        };
        let Some(Some(filter)) = self.registered_filters.get(idx) else {
            return;
        };
        self.find_entities(center, radius, filter, out);
    }

    /// Executes `TheSim:CountEntities` without sorting or allocating a result list.
    pub fn count_entities(&self, center: Vec3, radius: f32, filter: &TagFilter) -> usize {
        if radius < 0.0 || !radius.is_finite() || self.live_count == 0 {
            return 0;
        }
        let r2 = radius * radius;
        let min_cx = ((center.x - radius) * INV_CELL_SIZE).floor() as i32;
        let max_cx = ((center.x + radius) * INV_CELL_SIZE).floor() as i32;
        let min_cz = ((center.z - radius) * INV_CELL_SIZE).floor() as i32;
        let max_cz = ((center.z + radius) * INV_CELL_SIZE).floor() as i32;

        let mut count = 0usize;
        let span_cells = (max_cx as i64 - min_cx as i64 + 1)
            .saturating_mul(max_cz as i64 - min_cz as i64 + 1);

        if span_cells as usize > self.cells.len() * 2 + 16 {
            for (&(cx, cz), bucket) in &self.cells {
                if cx < min_cx || cx > max_cx || cz < min_cz || cz > max_cz {
                    continue;
                }
                count += self.count_bucket(bucket, center, r2, filter);
            }
        } else {
            for cz in min_cz..=max_cz {
                for cx in min_cx..=max_cx {
                    if let Some(bucket) = self.cells.get(&(cx, cz)) {
                        count += self.count_bucket(bucket, center, r2, filter);
                    }
                }
            }
        }
        count
    }

    #[inline]
    fn count_bucket(&self, bucket: &[usize], center: Vec3, r2: f32, filter: &TagFilter) -> usize {
        let mut c = 0;
        for &slot in bucket {
            let e = &self.entries[slot];
            if e.alive && filter.matches(&e.tags) && e.pos.dist_sq(center) <= r2 {
                c += 1;
            }
        }
        c
    }

    /// World-wide lookup (`TheSim:FindFirstEntityWithTag`), deterministic by earliest `bucket_seq`.
    pub fn find_first_with_tag(&self, tag: TagId) -> Option<Guid> {
        let mut best: Option<(u64, Guid)> = None;
        for e in &self.entries {
            if e.alive && e.tags.contains(tag) {
                match best {
                    None => best = Some((e.bucket_seq, e.guid)),
                    Some((seq, _)) if e.bucket_seq < seq => best = Some((e.bucket_seq, e.guid)),
                    _ => {}
                }
            }
        }
        best.map(|(_, g)| g)
    }

    /// Exhaustive O(N) reference scan used by parity fuzz tests to guarantee 100% grid equivalence.
    #[cfg(test)]
    pub(crate) fn find_entities_exhaustive_ref(
        &self,
        center: Vec3,
        radius: f32,
        filter: &TagFilter,
        out: &mut Vec<Guid>,
    ) {
        out.clear();
        if radius < 0.0 || !radius.is_finite() {
            return;
        }
        let r2 = radius * radius;
        let mut hits: Vec<(f32, u64, Guid)> = Vec::new();
        for e in &self.entries {
            if !e.alive || !filter.matches(&e.tags) {
                continue;
            }
            let d2 = e.pos.dist_sq(center);
            if d2 <= r2 {
                hits.push((d2, e.bucket_seq, e.guid));
            }
        }
        hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, _, g) in hits {
            out.push(g);
        }
    }
}
