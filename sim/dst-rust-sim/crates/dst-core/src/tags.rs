use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// Number of hot tags mapped into the inline `u128` bitset (`TagId(0..128)`).
pub const HOT_TAG_LIMIT: u32 = 128;

/// Interned case-insensitive entity tag identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct TagId(pub u32);

impl TagId {
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn hot_mask(self) -> Option<u128> {
        if self.0 < HOT_TAG_LIMIT {
            Some(1u128 << self.0)
        } else {
            None
        }
    }
}

/// Compact per-entity tag container using a 128-bit inline hot mask plus sorted overflow vector.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagSet {
    pub hot_bits: u128,
    pub overflow: Vec<TagId>,
}

impl TagSet {
    pub const fn new() -> Self {
        Self {
            hot_bits: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    pub fn insert(&mut self, id: TagId) -> bool {
        if let Some(mask) = id.hot_mask() {
            let had = (self.hot_bits & mask) != 0;
            self.hot_bits |= mask;
            !had
        } else {
            match self.overflow.binary_search(&id) {
                Ok(_) => false,
                Err(pos) => {
                    self.overflow.insert(pos, id);
                    true
                }
            }
        }
    }

    #[inline]
    pub fn remove(&mut self, id: TagId) -> bool {
        if let Some(mask) = id.hot_mask() {
            let had = (self.hot_bits & mask) != 0;
            self.hot_bits &= !mask;
            had
        } else {
            match self.overflow.binary_search(&id) {
                Ok(pos) => {
                    self.overflow.remove(pos);
                    true
                }
                Err(_) => false,
            }
        }
    }

    #[inline]
    pub fn contains(&self, id: TagId) -> bool {
        if let Some(mask) = id.hot_mask() {
            (self.hot_bits & mask) != 0
        } else {
            self.overflow.binary_search(&id).is_ok()
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.hot_bits = 0;
        self.overflow.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hot_bits == 0 && self.overflow.is_empty()
    }

    /// Evaluates DST `FindEntities` tag filter semantics:
    /// - All `must` tags present
    /// - No `cant` tags present (exclusion wins)
    /// - If `has_oneof` is true, at least one `oneof` tag present (`mustoneof = {}` sets `has_oneof = false` -> matches all!)
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn matches_filter(
        &self,
        must_hot: u128,
        cant_hot: u128,
        oneof_hot: u128,
        must_overflow: &[TagId],
        cant_overflow: &[TagId],
        oneof_overflow: &[TagId],
        has_oneof: bool,
    ) -> bool {
        if (self.hot_bits & cant_hot) != 0 {
            return false;
        }
        if (self.hot_bits & must_hot) != must_hot {
            return false;
        }
        if !cant_overflow.is_empty() && cant_overflow.iter().any(|&t| self.contains(t)) {
            return false;
        }
        if !must_overflow.is_empty() && !must_overflow.iter().all(|&t| self.contains(t)) {
            return false;
        }
        if has_oneof {
            let hit_hot = (self.hot_bits & oneof_hot) != 0;
            if !hit_hot
                && (oneof_overflow.is_empty()
                    || !oneof_overflow.iter().any(|&t| self.contains(t)))
            {
                return false;
            }
        }
        true
    }
}

/// Case-insensitive tag interner (live build `768999` confirmed DST entity tags are ASCII case-insensitive).
#[derive(Clone, Debug, Default)]
pub struct TagInterner {
    to_id: FxHashMap<String, TagId>,
    names: Vec<String>,
}

impl TagInterner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns `tag` (ASCII-lowercased), returning its stable [`TagId`].
    pub fn intern(&mut self, tag: &str) -> TagId {
        // Fast path when already lowercase to avoid String allocation on repeated lookups.
        if !tag.bytes().any(|b| b.is_ascii_uppercase()) {
            if let Some(&id) = self.to_id.get(tag) {
                return id;
            }
            let id = TagId(self.names.len() as u32);
            let owned = tag.to_owned();
            self.names.push(owned.clone());
            self.to_id.insert(owned, id);
            return id;
        }
        let lower = tag.to_ascii_lowercase();
        if let Some(&id) = self.to_id.get(&lower) {
            return id;
        }
        let id = TagId(self.names.len() as u32);
        self.names.push(lower.clone());
        self.to_id.insert(lower, id);
        id
    }

    /// Looks up an already-interned tag (ASCII case-insensitive) without mutating the table.
    pub fn lookup(&self, tag: &str) -> Option<TagId> {
        if !tag.bytes().any(|b| b.is_ascii_uppercase()) {
            self.to_id.get(tag).copied()
        } else {
            let lower = tag.to_ascii_lowercase();
            self.to_id.get(&lower).copied()
        }
    }

    #[inline]
    pub fn name(&self, id: TagId) -> Option<&str> {
        self.names.get(id.0 as usize).map(String::as_str)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}
