//! Minimal zero-dependency JSON parser and serializer helpers for FFI config and replay export.

use std::collections::BTreeMap;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        let n = self.as_f64()?;
        if !n.is_finite() {
            return None;
        }
        let f = n as f32;
        if f.is_finite() { Some(f) } else { None }
    }
    pub fn as_u32(&self) -> Option<u32> {
        let n = self.as_f64()?;
        if n.is_finite() && n.fract() == 0.0 && n >= 0.0 && n <= u32::MAX as f64 {
            Some(n as u32)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object().and_then(|m| m.get(key))
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(Value::as_f32)
    }
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get(key).and_then(Value::as_u32)
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Value::as_bool)
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }
}

#[derive(Clone, Debug)]
pub struct ParseError {
    pub pos: usize,
    pub msg: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON parse error at byte {}: {}", self.pos, self.msg)
    }
}

impl std::error::Error for ParseError {}

const MAX_JSON_DEPTH: usize = 64;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn err<T>(&self, msg: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError {
            pos: self.pos,
            msg: msg.into(),
        })
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Value, ParseError> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", Value::Null),
            Some(b't') => self.parse_literal(b"true", Value::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Value::Bool(false)),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number().map(Value::Number),
            Some(c) => self.err(format!("unexpected byte '{}'", c as char)),
            None => self.err("unexpected EOF"),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: Value) -> Result<Value, ParseError> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            self.err("invalid literal")
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ParseError> {
        if self.pos + 4 > self.bytes.len() {
            return self.err("truncated \\u escape");
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| ParseError { pos: self.pos, msg: "bad utf8 in \\u".into() })?;
        let code = u16::from_str_radix(s, 16)
            .map_err(|_| ParseError { pos: self.pos, msg: "bad hex in \\u".into() })?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, ParseError> {
        if self.peek() != Some(b'"') {
            return self.err("expected '\"'");
        }
        self.pos += 1;
        let mut out = String::new();
        let mut start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| ParseError { pos: start, msg: "invalid utf8".into() })?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            } else if b == b'\\' {
                if start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| ParseError { pos: start, msg: "invalid utf8".into() })?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = match self.peek() {
                    Some(c) => {
                        self.pos += 1;
                        c
                    }
                    None => return self.err("truncated escape"),
                };
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let c1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&c1) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return self.err("missing low surrogate");
                            }
                            self.pos += 2;
                            let c2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&c2) {
                                return self.err("invalid low surrogate");
                            }
                            let cp = 0x10000 + (((c1 - 0xD800) as u32) << 10) + ((c2 - 0xDC00) as u32);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| ParseError { pos: self.pos, msg: "invalid codepoint".into() })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(c1 as u32)
                                .ok_or_else(|| ParseError { pos: self.pos, msg: "unpaired surrogate".into() })?;
                            out.push(ch);
                        }
                    }
                    _ => return self.err("invalid escape char"),
                }
                start = self.pos;
            } else if b < 0x20 {
                return self.err("unescaped control char");
            } else {
                self.pos += 1;
            }
        }
        self.err("unterminated string")
    }

    fn parse_number(&mut self) -> Result<f64, ParseError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return self.err("leading zero in number");
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
            }
            _ => return self.err("expected digit"),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let mut frac = 0usize;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
                frac += 1;
            }
            if frac == 0 {
                return self.err("expected fraction digit");
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut exp = 0usize;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
                exp += 1;
            }
            if exp == 0 {
                return self.err("expected exponent digit");
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ParseError { pos: start, msg: "bad utf8 in number".into() })?;
        let n = s
            .parse::<f64>()
            .map_err(|_| ParseError { pos: start, msg: format!("invalid number '{s}'") })?;
        if !n.is_finite() {
            return Err(ParseError {
                pos: start,
                msg: format!("non-finite number '{s}'"),
            });
        }
        Ok(n)
    }

    fn enter_container(&mut self) -> Result<(), ParseError> {
        if self.depth >= MAX_JSON_DEPTH {
            return self.err(format!("JSON nesting exceeds max depth {MAX_JSON_DEPTH}"));
        }
        self.depth += 1;
        Ok(())
    }

    fn parse_array(&mut self) -> Result<Value, ParseError> {
        self.enter_container()?;
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Array(items));
                }
                _ => return self.err("expected ',' or ']'"),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, ParseError> {
        self.enter_container()?;
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return self.err("expected ':'");
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Object(map));
                }
                _ => return self.err("expected ',' or '}'"),
            }
        }
    }
}

pub fn parse(input: &str) -> Result<Value, ParseError> {
    let mut p = Parser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return p.err("trailing data");
    }
    Ok(val)
}

pub fn escape_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[inline]
pub fn fmt_f32(out: &mut String, v: f32) {
    use std::fmt::Write;
    if v.is_finite() {
        let _ = write!(out, "{:.3}", v);
    } else {
        out.push_str("null");
    }
}
