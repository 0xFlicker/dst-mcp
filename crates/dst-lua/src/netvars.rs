use crate::host::HostState;
use crate::lunar::export_lunar_class;
use dst_core::{klei_hash_bytes, Guid};
use mlua::{Lua, Table, UserData, UserDataMethods, Value};
use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::rc::Rc;

/// Maximum element count for DST `net_*array` types (`scripts/netvars.lua:18-20`).
pub const MAX_NET_ARRAY_LEN: usize = 31;

/// All 15 native C++ `net_*` variable types in DST build `768999`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NetVarKind {
    Bool,
    TinyByte,
    SmallByte,
    Byte,
    ShortInt,
    UShortInt,
    Int,
    UInt,
    Float,
    Hash,
    String,
    Entity,
    ByteArray,
    SmallByteArray,
    UShortArray,
}

impl NetVarKind {
    pub const fn lua_name(self) -> &'static str {
        match self {
            Self::Bool => "net_bool",
            Self::TinyByte => "net_tinybyte",
            Self::SmallByte => "net_smallbyte",
            Self::Byte => "net_byte",
            Self::ShortInt => "net_shortint",
            Self::UShortInt => "net_ushortint",
            Self::Int => "net_int",
            Self::UInt => "net_uint",
            Self::Float => "net_float",
            Self::Hash => "net_hash",
            Self::String => "net_string",
            Self::Entity => "net_entity",
            Self::ByteArray => "net_bytearray",
            Self::SmallByteArray => "net_smallbytearray",
            Self::UShortArray => "net_ushortarray",
        }
    }

    pub fn default_value(self) -> NetVarValue {
        match self {
            Self::Bool => NetVarValue::Bool(false),
            Self::TinyByte | Self::SmallByte | Self::Byte | Self::UShortInt | Self::UInt | Self::Hash => {
                NetVarValue::UInt(0)
            }
            Self::ShortInt | Self::Int => NetVarValue::Int(0),
            Self::Float => NetVarValue::Float(0.0),
            Self::String => NetVarValue::String(String::new()),
            Self::Entity => NetVarValue::Entity(None),
            Self::ByteArray | Self::SmallByteArray | Self::UShortArray => {
                NetVarValue::U16Array(Vec::new())
            }
        }
    }
}

/// Typed stored value for a DST network variable.
#[derive(Clone, Debug, PartialEq)]
pub enum NetVarValue {
    Bool(bool),
    Int(i32),
    UInt(u32),
    Float(f32),
    String(String),
    Entity(Option<Guid>),
    U16Array(Vec<u16>),
}

/// Handle to a registered network variable inside [`NetVarStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NetVarId(pub u32);

#[derive(Clone, Debug)]
pub struct NetVarRecord {
    pub guid: Guid,
    pub name: String,
    pub dirty_event: Option<String>,
    pub kind: NetVarKind,
    pub value: NetVarValue,
    /// Set by `set_local(x)` so the next `set(x)` ALWAYS fires `dirty_event` (`scripts/netvars.lua:54`).
    pub local_dirty: bool,
    /// Prevents queuing duplicate dirty events before flush.
    pub dirty_queued: bool,
    /// `false` once superseded by redeclaration or entity retirement so old handles are inert.
    pub active: bool,
}

/// Authoritative store of all entity network variables and pending dirty-event queue.
#[derive(Debug, Default)]
pub struct NetVarStore {
    vars: Vec<NetVarRecord>,
    by_entity_name: FxHashMap<(Guid, String), NetVarId>,
    dirty_queue: Vec<NetVarId>,
}

impl NetVarStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares or replaces a network variable on `guid`.
    ///
    /// On redeclaration of `(guid, name)`, any pending dirty-queue entry for the earlier record is
    /// removed and the superseded handle becomes inert (`active = false`) so duplicate dirty events
    /// and cross-type handle corruption cannot occur.
    pub fn declare(
        &mut self,
        guid: Guid,
        name: String,
        dirty_event: Option<String>,
        kind: NetVarKind,
    ) -> NetVarId {
        if let Some(old_id) = self.by_entity_name.remove(&(guid, name.clone())) {
            self.dirty_queue.retain(|&queued| queued != old_id);
            if let Some(old_rec) = self.vars.get_mut(old_id.0 as usize) {
                old_rec.dirty_queued = false;
                old_rec.active = false;
            }
        }
        let id = NetVarId(self.vars.len() as u32);
        self.by_entity_name.insert((guid, name.clone()), id);
        self.vars.push(NetVarRecord {
            guid,
            name,
            dirty_event,
            kind,
            value: kind.default_value(),
            local_dirty: false,
            dirty_queued: false,
            active: true,
        });
        id
    }

    pub fn get(&self, id: NetVarId) -> Option<&NetVarRecord> {
        self.vars.get(id.0 as usize).filter(|r| r.active)
    }

    /// Applies `netvar:set(val)` — triggers dirty event if value changed OR `set_local` was used.
    pub fn set(&mut self, id: NetVarId, new_val: NetVarValue) {
        let Some(rec) = self.vars.get_mut(id.0 as usize) else {
            return;
        };
        if !rec.active {
            return;
        }
        let changed = rec.value != new_val;
        rec.value = new_val;
        let should_fire = changed || rec.local_dirty;
        rec.local_dirty = false;
        if should_fire && rec.dirty_event.is_some() && !rec.dirty_queued {
            rec.dirty_queued = true;
            self.dirty_queue.push(id);
        }
    }

    /// Applies `netvar:set_local(val)` — updates value silently without firing dirty event,
    /// marking `local_dirty = true` so the next `set(x)` always fires dirty (`net_event:push()`!).
    pub fn set_local(&mut self, id: NetVarId, new_val: NetVarValue) {
        let Some(rec) = self.vars.get_mut(id.0 as usize) else {
            return;
        };
        if !rec.active {
            return;
        }
        rec.value = new_val;
        rec.local_dirty = true;
    }

    /// Drains all queued `(guid, dirty_event)` pairs to fire before the next Lua `Update`.
    pub fn drain_dirty_events(&mut self, out: &mut Vec<(Guid, String)>) {
        for id in self.dirty_queue.drain(..) {
            if let Some(rec) = self.vars.get_mut(id.0 as usize) {
                rec.dirty_queued = false;
                if rec.active {
                    if let Some(ev) = &rec.dirty_event {
                        out.push((rec.guid, ev.clone()));
                    }
                }
            }
        }
    }

    /// Drains queued dirty events belonging specifically to `guid` (`Entity:FlushLocalDirtyNetVars`).
    pub fn drain_dirty_events_for_entity(&mut self, guid: Guid, out: &mut Vec<(Guid, String)>) {
        let mut remaining = Vec::new();
        for id in self.dirty_queue.drain(..) {
            if let Some(rec) = self.vars.get_mut(id.0 as usize) {
                if rec.guid == guid {
                    rec.dirty_queued = false;
                    if rec.active {
                        if let Some(ev) = &rec.dirty_event {
                            out.push((rec.guid, ev.clone()));
                        }
                    }
                    continue;
                }
            }
            remaining.push(id);
        }
        self.dirty_queue = remaining;
    }

    /// Clears references for a retired entity so stale dirty events are never dispatched.
    pub fn remove_entity(&mut self, guid: Guid) {
        self.dirty_queue.retain(|&id| {
            self.vars
                .get(id.0 as usize)
                .is_some_and(|r| r.active && r.guid != guid)
        });
        let retired_ids: Vec<NetVarId> = self
            .by_entity_name
            .iter()
            .filter_map(|((g, _), &id)| (*g == guid).then_some(id))
            .collect();
        for id in retired_ids {
            if let Some(rec) = self.vars.get_mut(id.0 as usize) {
                rec.active = false;
                rec.dirty_queued = false;
            }
        }
        self.by_entity_name.retain(|(g, _), _| *g != guid);
    }

    /// Reads the current typed value by `(guid, name)` (helpful for Rust tests and `dst-rl`).
    pub fn value_by_name(&self, guid: Guid, name: &str) -> Option<&NetVarValue> {
        let id = self.by_entity_name.get(&(guid, name.to_owned()))?;
        self.vars
            .get(id.0 as usize)
            .filter(|r| r.active)
            .map(|r| &r.value)
    }
}

fn coerce_lua_to_netvar(kind: NetVarKind, val: Value) -> mlua::Result<NetVarValue> {
    let as_f64 = |v: &Value| -> f64 {
        match v {
            Value::Integer(i) => *i as f64,
            Value::Number(n) if n.is_finite() => *n,
            Value::Boolean(true) => 1.0,
            _ => 0.0,
        }
    };
    Ok(match kind {
        NetVarKind::Bool => {
            let b = !matches!(val, Value::Nil | Value::Boolean(false));
            NetVarValue::Bool(b)
        }
        NetVarKind::TinyByte => NetVarValue::UInt((as_f64(&val).clamp(0.0, 7.0) as u32) & 0x07),
        NetVarKind::SmallByte => NetVarValue::UInt((as_f64(&val).clamp(0.0, 63.0) as u32) & 0x3F),
        NetVarKind::Byte => NetVarValue::UInt((as_f64(&val).clamp(0.0, 255.0) as u32) & 0xFF),
        NetVarKind::ShortInt => {
            NetVarValue::Int(as_f64(&val).clamp(i16::MIN as f64, i16::MAX as f64) as i32)
        }
        NetVarKind::UShortInt => NetVarValue::UInt(as_f64(&val).clamp(0.0, u16::MAX as f64) as u32),
        NetVarKind::Int => {
            NetVarValue::Int(as_f64(&val).clamp(i32::MIN as f64, i32::MAX as f64) as i32)
        }
        NetVarKind::UInt => NetVarValue::UInt(as_f64(&val).clamp(0.0, u32::MAX as f64) as u32),
        NetVarKind::Float => NetVarValue::Float(as_f64(&val) as f32),
        NetVarKind::Hash => match val {
            Value::Nil => NetVarValue::UInt(0),
            Value::String(s) => NetVarValue::UInt(klei_hash_bytes(&s.as_bytes())),
            Value::Integer(i) => NetVarValue::UInt(i as u32),
            Value::Number(n) if n.is_finite() => NetVarValue::UInt((n.trunc() as i64) as u32),
            _ => NetVarValue::UInt(0),
        },
        NetVarKind::String => match val {
            Value::Nil => NetVarValue::String(String::new()),
            Value::String(s) => NetVarValue::String(s.to_string_lossy()),
            Value::Integer(i) => NetVarValue::String(i.to_string()),
            Value::Number(n) => NetVarValue::String(n.to_string()),
            _ => NetVarValue::String(String::new()),
        },
        NetVarKind::Entity => match val {
            Value::Nil => NetVarValue::Entity(None),
            Value::Table(t) => {
                let g: Option<u32> = t.raw_get("GUID").ok();
                NetVarValue::Entity(g.map(Guid))
            }
            Value::Integer(g) if g > 0 => NetVarValue::Entity(Some(Guid(g as u32))),
            Value::Number(g) if g > 0.0 => NetVarValue::Entity(Some(Guid(g as u32))),
            _ => NetVarValue::Entity(None),
        },
        NetVarKind::ByteArray | NetVarKind::SmallByteArray | NetVarKind::UShortArray => {
            let max_elem = match kind {
                NetVarKind::SmallByteArray => 63.0,
                NetVarKind::ByteArray => 255.0,
                NetVarKind::UShortArray => u16::MAX as f64,
                _ => unreachable!(),
            };
            let mut out = Vec::new();
            if let Value::Table(tbl) = val {
                let len = tbl.raw_len().min(MAX_NET_ARRAY_LEN);
                out.reserve(len);
                for i in 1..=len {
                    let elem: Value = tbl.raw_get(i)?;
                    out.push(as_f64(&elem).clamp(0.0, max_elem) as u16);
                }
            }
            NetVarValue::U16Array(out)
        }
    })
}

fn netvar_to_lua(lua: &Lua, val: &NetVarValue) -> mlua::Result<Value> {
    Ok(match val {
        NetVarValue::Bool(b) => Value::Boolean(*b),
        NetVarValue::Int(i) => Value::Number(*i as f64),
        NetVarValue::UInt(u) => Value::Number(*u as f64),
        NetVarValue::Float(f) => Value::Number(*f as f64),
        NetVarValue::String(s) => Value::String(lua.create_string(s)?),
        NetVarValue::Entity(None) => Value::Nil,
        NetVarValue::Entity(Some(guid)) => {
            if let Ok(ents) = lua.globals().raw_get::<Table>("Ents") {
                ents.raw_get::<Value>(guid.0).unwrap_or(Value::Nil)
            } else {
                Value::Nil
            }
        }
        NetVarValue::U16Array(arr) => {
            let tbl = lua.create_table_with_capacity(arr.len(), 0)?;
            for (i, &v) in arr.iter().enumerate() {
                tbl.raw_set(i + 1, v as f64)?;
            }
            Value::Table(tbl)
        }
    })
}

/// Shared userdata handle for any of the 15 `net_*` variable types.
#[derive(Clone)]
pub struct NetVarHandle {
    pub id: NetVarId,
    pub kind: NetVarKind,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for NetVarHandle {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("set", |_, this, val: Value| {
            let coerced = coerce_lua_to_netvar(this.kind, val)?;
            this.state.borrow_mut().netvars.set(this.id, coerced);
            Ok(())
        });

        methods.add_method("set_local", |_, this, val: Value| {
            let coerced = coerce_lua_to_netvar(this.kind, val)?;
            this.state.borrow_mut().netvars.set_local(this.id, coerced);
            Ok(())
        });

        methods.add_method("value", |lua, this, ()| {
            let st = this.state.borrow();
            match st.netvars.get(this.id) {
                Some(rec) => netvar_to_lua(lua, &rec.value),
                None => Ok(Value::Nil),
            }
        });
    }
}

/// Registers all 15 `net_*` constructors globally on `_G` (with `set`, `set_local`, `value`).
pub fn register_netvars(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    // Export shared `NetVar` class table (all 15 types share identical 3-method Lunar layout)
    let sample = NetVarHandle {
        id: NetVarId(u32::MAX),
        kind: NetVarKind::Bool,
        state: Rc::clone(state),
    };
    let _ = export_lunar_class(lua, "NetVar", sample, &[])?;

    const ALL_KINDS: [NetVarKind; 15] = [
        NetVarKind::Bool,
        NetVarKind::TinyByte,
        NetVarKind::SmallByte,
        NetVarKind::Byte,
        NetVarKind::ShortInt,
        NetVarKind::UShortInt,
        NetVarKind::Int,
        NetVarKind::UInt,
        NetVarKind::Float,
        NetVarKind::Hash,
        NetVarKind::String,
        NetVarKind::Entity,
        NetVarKind::ByteArray,
        NetVarKind::SmallByteArray,
        NetVarKind::UShortArray,
    ];

    let globals = lua.globals();
    for kind in ALL_KINDS {
        let st_clone = Rc::clone(state);
        let ctor = lua.create_function(
            move |_, (guid_num, name, dirty_event): (u32, String, Option<String>)| {
                let id = st_clone.borrow_mut().netvars.declare(
                    Guid(guid_num),
                    name,
                    dirty_event.filter(|s| !s.is_empty()),
                    kind,
                );
                Ok(NetVarHandle {
                    id,
                    kind,
                    state: Rc::clone(&st_clone),
                })
            },
        )?;
        globals.set(kind.lua_name(), ctor)?;
    }

    Ok(())
}
