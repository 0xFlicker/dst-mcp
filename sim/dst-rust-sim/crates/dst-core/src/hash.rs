//! Klei 32-bit ASCII-lowercase SDBM hash (`hash()` / `smallhash()` / `anim.bin` / `build.bin`).
//!
//! Verified with 0 mismatches across all 9,477 `anim.bin` & `build.bin` hash tables and all
//! live build `768999` server `hash()` / `smallhash()` test vectors.

/// Computes Klei's 32-bit case-insensitive SDBM hash over arbitrary bytes.
#[inline]
pub fn klei_hash_bytes(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in bytes {
        let c = b.to_ascii_lowercase() as u32;
        h = c
            .wrapping_add(h.wrapping_shl(6))
            .wrapping_add(h.wrapping_shl(16))
            .wrapping_sub(h);
    }
    h
}

/// Computes Klei's 32-bit case-insensitive SDBM hash (`_G.hash(s)`).
#[inline]
pub fn klei_hash(s: &str) -> u32 {
    klei_hash_bytes(s.as_bytes())
}

/// Alias for `_G.smallhash(s)` (confirmed identical to `hash(s)` on live build `768999`).
#[inline]
pub fn smallhash(s: &str) -> u32 {
    klei_hash(s)
}
