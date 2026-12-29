//! Fast, zero-dependency streaming lexical helpers for DST `DataDumper` & `tablefunctions` saves.
//!
//! Tracks string literals (with escapes) and nested brace depth so top-level table fields are
//! never confused with identically named nested keys (e.g., `topology.overrides.roads="default"`
//! vs top-level `map.roads={...}`, or `overrides.prefab` vs `map.prefab`).

/// Extracts the inner `{...}` body (excluding outer braces) returned by
/// `tablefunctions["<fn_name>"] = function() return { ... } end`.
pub fn extract_tablefunction_body<'a>(src: &'a str, fn_name: &str) -> Option<&'a str> {
    let needle = format!("tablefunctions[\"{fn_name}\"]");
    let start = src.find(&needle)?;
    let rest = &src[start + needle.len()..];
    let ret_pos = rest.find("return")?;
    let after_ret = &rest[ret_pos + "return".len()..];
    let open_rel = after_ret.find('{')?;
    let open_abs = start + needle.len() + ret_pos + "return".len() + open_rel;
    let (inner, _) = extract_balanced_braces(src, open_abs)?;
    Some(inner)
}

/// Scans all `tablefunctions["ents_<prefab>_fn"] = function() return { ... } end` blocks.
pub fn iter_ent_tablefunctions(src: &str) -> Vec<(&str, &str)> {
    const PREFIX: &str = "tablefunctions[\"ents_";
    const SUFFIX: &str = "_fn\"]";
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut cursor = 0usize;

    while let Some(rel) = src[cursor..].find(PREFIX) {
        let pos = cursor + rel;
        let name_start = pos + PREFIX.len();
        let Some(suf_rel) = src[name_start..].find(SUFFIX) else {
            break;
        };
        let prefab = &src[name_start..name_start + suf_rel];
        let after_header = name_start + suf_rel + SUFFIX.len();

        // Distinguish definition (`= function()`) from invocation (`()`).
        let trimmed = src[after_header..].trim_start();
        if !trimmed.starts_with('=') {
            cursor = after_header;
            continue;
        }
        let eq_offset = src[after_header..].len() - trimmed.len();
        let after_eq = after_header + eq_offset + 1;
        let Some(ret_rel) = src[after_eq..].find("return") else {
            cursor = after_eq;
            continue;
        };
        let after_ret = after_eq + ret_rel + "return".len();
        let Some(open_rel) = src[after_ret..].find('{') else {
            cursor = after_ret;
            continue;
        };
        let open_abs = after_ret + open_rel;
        if let Some((inner, close_abs)) = extract_balanced_braces(src, open_abs) {
            out.push((prefab, inner));
            cursor = (close_abs + 1).min(bytes.len());
        } else {
            break;
        }
    }
    out
}

/// Returns `(inner_slice, closing_brace_index)` for a `{...}` block starting at `open_idx`.
pub fn extract_balanced_braces(src: &str, open_idx: usize) -> Option<(&str, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(open_idx) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
        } else {
            match b {
                b'"' | b'\'' => {
                    in_str = true;
                    quote = b;
                }
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((&src[open_idx + 1..i], i));
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Iterates top-level (`depth == 0`) key-value fields inside a Lua table body (without outer `{}`).
///
/// Handles both `ident=val` and `["key"]=val` / `[123]=val`, preserving nested `{...}` and quoted
/// string values intact without descending into sub-tables.
pub fn iter_top_level_fields(table_inner: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    for entry in iter_top_level_array_items(table_inner) {
        if let Some((k, v)) = split_top_level_kv(entry) {
            out.push((k, v));
        }
    }
    out
}

/// Splits a Lua table body (without outer `{}`) into its top-level comma/semicolon-separated items.
pub fn iter_top_level_array_items(table_inner: &str) -> Vec<&str> {
    let bytes = table_inner.as_bytes();
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;
    let mut item_start = 0usize;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => {
                in_str = true;
                quote = b;
            }
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b',' | b';' if depth == 0 && bracket_depth == 0 => {
                let slice = table_inner[item_start..i].trim();
                if !slice.is_empty() {
                    out.push(slice);
                }
                item_start = i + 1;
            }
            _ => {}
        }
    }
    let tail = table_inner[item_start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn split_top_level_kv(entry: &str) -> Option<(&str, &str)> {
    let bytes = entry.as_bytes();
    let mut depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut in_str = false;
    let mut quote = b'"';
    let mut esc = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == quote {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => {
                in_str = true;
                quote = b;
            }
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b'[' => bracket_depth += 1,
            b']' => bracket_depth = bracket_depth.saturating_sub(1),
            b'=' if depth == 0 && bracket_depth == 0 => {
                let raw_k = entry[..i].trim();
                let raw_v = entry[i + 1..].trim();
                let key = normalize_key(raw_k);
                return Some((key, raw_v));
            }
            _ => {}
        }
    }
    None
}

/// Strips an optional top-level key prefix (`[13]=...` or `key=...`) from a sparse Lua table entry.
pub fn strip_optional_key_prefix(entry: &str) -> &str {
    split_top_level_kv(entry).map(|(_, v)| v).unwrap_or(entry.trim())
}

fn normalize_key(raw_k: &str) -> &str {
    let k = raw_k.trim();
    if k.starts_with('[') && k.ends_with(']') && k.len() >= 2 {
        let inner = k[1..k.len() - 1].trim();
        if inner.len() >= 2
            && ((inner.starts_with('"') && inner.ends_with('"'))
                || (inner.starts_with('\'') && inner.ends_with('\'')))
        {
            return &inner[1..inner.len() - 1];
        }
        return inner;
    }
    k
}

/// Strips outer `{` and `}` from a Lua table literal.
pub fn strip_braces(val: &str) -> Option<&str> {
    let t = val.trim();
    if t.starts_with('{') && t.ends_with('}') && t.len() >= 2 {
        Some(&t[1..t.len() - 1])
    } else {
        None
    }
}

/// Unquotes and unescapes a Lua string literal (`"..."` or `'...'`).
pub fn parse_lua_string(val: &str) -> Option<String> {
    let t = val.trim();
    if t.len() < 2 {
        return None;
    }
    let first = t.as_bytes()[0];
    let last = t.as_bytes()[t.len() - 1];
    if !((first == b'"' && last == b'"') || (first == b'\'' && last == b'\'')) {
        return None;
    }
    let inner = &t[1..t.len() - 1];
    if !inner.contains('\\') {
        return Some(inner.to_string());
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some(other) => out.push(other),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

#[inline]
pub fn parse_lua_f32(val: &str) -> Option<f32> {
    val.trim().parse::<f32>().ok()
}

#[inline]
pub fn parse_lua_u32(val: &str) -> Option<u32> {
    val.trim()
        .parse::<u32>()
        .ok()
        .or_else(|| val.trim().parse::<f64>().ok().map(|f| f as u32))
}

#[inline]
pub fn parse_lua_u64(val: &str) -> Option<u64> {
    val.trim()
        .parse::<u64>()
        .ok()
        .or_else(|| val.trim().parse::<f64>().ok().map(|f| f as u64))
}

#[inline]
pub fn parse_lua_bool(val: &str) -> Option<bool> {
    match val.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

/// Parses a Lua array of string literals: `{"a","b","c"}`.
pub fn parse_lua_string_array(val: &str) -> Vec<String> {
    let Some(inner) = strip_braces(val) else {
        return Vec::new();
    };
    iter_top_level_array_items(inner)
        .into_iter()
        .filter_map(parse_lua_string)
        .collect()
}

/// Parses a Lua pair of floats `{x, z}` (or `{x=..., y=...}`).
pub fn parse_lua_f32_pair(val: &str) -> Option<(f32, f32)> {
    let inner = strip_braces(val)?;
    let items = iter_top_level_array_items(inner);
    if items.len() < 2 {
        return None;
    }
    let a = parse_lua_f32(items[0])?;
    let b = parse_lua_f32(items[1])?;
    Some((a, b))
}
