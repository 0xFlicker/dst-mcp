use serde::{Deserialize, Serialize};
use std::fmt;

/// Monotonic 1-based DST entity GUID (`Ents[guid]`). Never reused within a simulation session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Guid(pub u32);

impl Guid {
    /// High bit reserved for static arena lights and creep circles.
    pub const STATIC_BASE: u32 = 1 << 31;
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Guid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GUID({})", self.0)
    }
}

/// Generational dense arena handle for O(1) Rust component storage without dangling reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EntityId {
    pub index: u32,
    pub generation: u32,
}

impl EntityId {
    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Deterministic monotonic GUID allocator starting at `1`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuidGenerator {
    next: u32,
}

impl Default for GuidGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl GuidGenerator {
    pub const fn new() -> Self {
        Self { next: 1 }
    }

    /// Allocates the next unique monotonic [`Guid`]. Panics when dynamic IDs are exhausted.
    #[inline]
    pub fn alloc(&mut self) -> Guid {
        let g = self.next;
        assert!(g < Guid::STATIC_BASE, "dynamic GUID range exhausted");
        self.next += 1;
        Guid(g)
    }

    /// Ensures future allocations are strictly greater than `min_seen`.
    #[inline]
    pub fn advance_past(&mut self, min_seen: Guid) {
        if min_seen.0 >= self.next {
            self.next = min_seen.0.checked_add(1).expect("GUID counter overflow");
        }
    }
}
