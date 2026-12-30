use crate::host::{ClientUserRecord, HostState};
use crate::lunar::{export_lunar_class, export_lunar_singleton, install_lua_const_stubs};
use dst_core::Guid;
use dst_world::ShardKind;
use mlua::{Lua, MultiValue, Table, UserData, UserDataMethods, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// `Network` native entity component (`inst.Network`, 18 Mach-O methods).
#[derive(Clone)]
pub struct NetworkCompProxy {
    pub guid: Guid,
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for NetworkCompProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("GetNetworkID", |_, this, ()| {
            let nid = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.network_id)
                .unwrap_or(this.guid.0);
            Ok(nid)
        });
        methods.add_method("GetUserID", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.user_id.clone())
                .unwrap_or_default())
        });
        methods.add_method("GetClientName", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.client_name.clone())
                .unwrap_or_default())
        });
        methods.add_method("SetClassifiedTarget", |_, this, target: Value| {
            let target_guid = match target {
                Value::Nil => None,
                Value::Table(t) => t.raw_get::<u32>("GUID").ok().map(Guid),
                _ => None,
            };
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.classified_target = target_guid;
            }
            Ok(())
        });
        methods.add_method("SetPlayerAge", |_, this, age: f64| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.player_age = age;
            }
            Ok(())
        });
        methods.add_method("GetPlayerAge", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.player_age)
                .unwrap_or(0.0))
        });
        methods.add_method("GetPlayerColour", |lua, this, ()| {
            let c = this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.player_colour)
                .unwrap_or([1.0, 1.0, 1.0, 1.0]);
            let t = lua.create_table_with_capacity(4, 0)?;
            for (i, v) in c.iter().enumerate() {
                t.raw_set(i + 1, *v as f64)?;
            }
            Ok(t)
        });
        methods.add_method("AddUserFlag", |_, this, flag: u32| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.user_flags |= flag;
            }
            Ok(())
        });
        methods.add_method("RemoveUserFlag", |_, this, flag: u32| {
            if let Some(rec) = this.state.borrow_mut().entities.get_mut(this.guid) {
                rec.user_flags &= !flag;
            }
            Ok(())
        });
        methods.add_method("GetUserFlags", |_, this, ()| {
            Ok(this
                .state
                .borrow()
                .entities
                .get(this.guid)
                .map(|r| r.user_flags)
                .unwrap_or(0))
        });
        methods.add_method("IsServerAdmin", |_, this, ()| {
            let st = this.state.borrow();
            let is_admin = st
                .entities
                .get(this.guid)
                .filter(|r| r.valid && !r.user_id.is_empty())
                .and_then(|r| st.registered_clients.get(&r.user_id))
                .is_some_and(|c| c.is_admin && c.entity_guid == Some(this.guid));
            Ok(is_admin)
        });
    }
}

/// Builds a DST `TheNet:GetClientTableForUser(userid)` record (`player_common.lua:1050`,
/// `player_common_extensions.lua:231`) strictly from an explicitly registered [`ClientUserRecord`].
fn build_client_table_entry(
    lua: &Lua,
    st: &HostState,
    client: &ClientUserRecord,
) -> mlua::Result<Table> {
    let live_ent = client
        .entity_guid
        .and_then(|g| st.entities.get(g).filter(|r| r.valid));
    let name = live_ent
        .filter(|r| !r.client_name.is_empty())
        .map(|r| r.client_name.as_str())
        .unwrap_or(client.name.as_str());
    let prefab = live_ent
        .filter(|r| !r.prefab.is_empty())
        .map(|r| r.prefab.as_str())
        .unwrap_or(client.prefab.as_str());
    let colour = live_ent.map(|r| r.player_colour).unwrap_or(client.colour);
    let playerage = live_ent.map(|r| r.player_age).unwrap_or(client.player_age);
    let userflags = live_ent.map(|r| r.user_flags).unwrap_or(client.user_flags);
    let netid = live_ent.map(|r| r.network_id).unwrap_or(client.netid);

    let colour_tbl = lua.create_table_with_capacity(4, 0)?;
    for (i, v) in colour.iter().enumerate() {
        colour_tbl.raw_set(i + 1, *v as f64)?;
    }

    let t = lua.create_table_with_capacity(0, 11)?;
    t.raw_set("userid", client.userid.as_str())?;
    t.raw_set("name", name)?;
    t.raw_set("prefab", prefab)?;
    t.raw_set("colour", colour_tbl)?;
    t.raw_set("playerage", playerage)?;
    t.raw_set("admin", client.is_admin)?;
    t.raw_set("friend", client.is_friend)?;
    t.raw_set("netid", netid.to_string())?;
    t.raw_set("performance", 0)?;
    t.raw_set("eventlevel", 0)?;
    t.raw_set("userflags", userflags)?;
    Ok(t)
}

fn is_client_active(st: &HostState, client: &ClientUserRecord) -> bool {
    if client.userid.is_empty() {
        return false;
    }
    match client.entity_guid {
        None => true,
        Some(g) => st
            .entities
            .get(g)
            .is_some_and(|r| r.valid && r.user_id == client.userid),
    }
}

/// `NetworkProxy` (`_G.TheNet`, 214 Mach-O methods — authoritative dedicated server mode).
#[derive(Clone)]
pub struct TheNetProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for TheNetProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("IsDedicated", |_, this, ()| {
            Ok(this.state.borrow().net_config.is_dedicated)
        });
        methods.add_method("GetIsServer", |_, this, ()| {
            Ok(this.state.borrow().net_config.is_server)
        });
        methods.add_method("GetIsClient", |_, this, ()| {
            Ok(this.state.borrow().net_config.is_client)
        });
        methods.add_method("GetIsMasterSimulation", |_, this, ()| {
            Ok(this.state.borrow().net_config.is_server)
        });
        methods.add_method("GetServerIsClientHosted", |_, this, ()| {
            Ok(this.state.borrow().net_config.is_client_hosted)
        });
        methods.add_method("GetIsHosting", |_, this, ()| {
            Ok(this.state.borrow().net_config.is_server)
        });
        methods.add_method("IsServerPaused", |_, this, ()| {
            Ok(this.state.borrow().clock.paused)
        });
        methods.add_method("SetServerPaused", |_, this, paused: bool| {
            this.state.borrow_mut().clock.paused = paused;
            Ok(())
        });
        methods.add_method("GetPVPEnabled", |_, this, ()| {
            Ok(this.state.borrow().net_config.pvp_enabled)
        });
        methods.add_method("GetServerGameMode", |_, this, ()| {
            Ok(this.state.borrow().net_config.game_mode.clone())
        });
        methods.add_method("GetSessionIdentifier", |_, this, ()| {
            Ok(this.state.borrow().net_config.session_id.clone())
        });
        methods.add_method("GetServerName", |_, this, ()| {
            Ok(this.state.borrow().net_config.server_name.clone())
        });
        methods.add_method("GetUserID", |_, this, ()| {
            Ok(this.state.borrow().net_config.local_user_id.clone())
        });
        methods.add_method("GetLocalUserName", |_, this, ()| {
            Ok(this.state.borrow().net_config.local_user_name.clone())
        });
        methods.add_method("GetServerMaxPlayers", |_, this, ()| {
            Ok(this.state.borrow().net_config.max_players)
        });
        methods.add_method("IsOnlineMode", |_, _, ()| Ok(false));
        methods.add_method("IsDedicatedOfflineCluster", |_, _, ()| Ok(true));
        methods.add_method("GetClientTable", |lua, this, ()| {
            let st = this.state.borrow();
            let mut active: Vec<&ClientUserRecord> = st
                .registered_clients
                .values()
                .filter(|c| is_client_active(&st, c))
                .collect();
            active.sort_by(|a, b| a.netid.cmp(&b.netid).then_with(|| a.userid.cmp(&b.userid)));
            let list = lua.create_table_with_capacity(active.len(), 0)?;
            for (i, client) in active.into_iter().enumerate() {
                list.raw_set(i + 1, build_client_table_entry(lua, &st, client)?)?;
            }
            Ok(list)
        });
        methods.add_method("GetClientTableForUser", |lua, this, uid: Option<String>| {
            let Some(uid) = uid.filter(|s| !s.is_empty()) else {
                return Ok(Value::Nil);
            };
            let st = this.state.borrow();
            let Some(client) = st
                .registered_clients
                .get(&uid)
                .filter(|c| is_client_active(&st, c))
            else {
                return Ok(Value::Nil);
            };
            Ok(Value::Table(build_client_table_entry(lua, &st, client)?))
        });
        methods.add_method("GetClientMetricsForUser", |lua, this, uid: Option<String>| {
            let Some(uid) = uid.filter(|s| !s.is_empty()) else {
                return Ok(Value::Nil);
            };
            let st = this.state.borrow();
            if !st
                .registered_clients
                .get(&uid)
                .is_some_and(|c| is_client_active(&st, c))
            {
                return Ok(Value::Nil);
            }
            let tbl = lua.create_table_with_capacity(0, 2)?;
            tbl.raw_set("play_instance", 1i32)?;
            tbl.raw_set("install_id", "dst-sim")?;
            Ok(Value::Table(tbl))
        });
        methods.add_method("GetServerModsEnabled", |_, _, ()| Ok(false));
        methods.add_method("GetWorldSessionFile", |_, _, ()| {
            Ok("session/0000000001".to_owned())
        });
        methods.add_method("GetCurrentSnapshot", |_, _, ()| Ok(1i32));
        methods.add_method("GetNetIdForUser", |_, _, _uid: Option<String>| Ok(1u32));
        methods.add_method("SendRPCToServer", |_, this, args: MultiValue| {
            let _ = (this, args);
            Ok(())
        });
    }
}

/// `ShardProxy` (`_G.TheShard`, 9 Mach-O methods).
#[derive(Clone)]
pub struct TheShardProxy {
    pub state: Rc<RefCell<HostState>>,
}

impl UserData for TheShardProxy {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("IsMaster", |_, this, ()| {
            Ok(!matches!(this.state.borrow().shard_kind, ShardKind::Caves))
        });
        methods.add_method("IsSecondary", |_, this, ()| {
            Ok(matches!(this.state.borrow().shard_kind, ShardKind::Caves))
        });
        methods.add_method("GetShardId", |_, this, ()| {
            let id = match this.state.borrow().shard_kind {
                ShardKind::Surface | ShardKind::Arena => "1",
                ShardKind::Caves => "2",
            };
            Ok(id.to_owned())
        });
        methods.add_method("IsMigrating", |_, _, ()| Ok(false));
        methods.add_method("IsPlayer", |_, _, ()| Ok(false));
        methods.add_method("GetDefaultShardEnabled", |_, _, ()| Ok(false));
        methods.add_method("GetSecondaryShardPlayerCounts", |_, _, ()| Ok(0i32));
    }
}

pub fn register_network_proxies(lua: &Lua, state: &Rc<RefCell<HostState>>) -> mlua::Result<()> {
    export_lunar_class(
        lua,
        "Network",
        NetworkCompProxy {
            guid: Guid::INVALID,
            state: Rc::clone(state),
        },
        &[
            "SetPlayerEquip",
            "SetPlayerSkin",
            "SetPlayerSkillSelection",
            "SetPlayerWorking",
            "SetIsServerAdmin",
            "SetConsecutiveMatchOverlays",
            "SetPlayerName",
        ],
    )?;

    let (net_tbl, _) = export_lunar_singleton(
        lua,
        "NetworkProxy",
        "TheNet",
        TheNetProxy {
            state: Rc::clone(state),
        },
        &[
            "Announce",
            "AnnounceDeath",
            "AnnounceResurrect",
            "AnnounceVoteResult",
            "Say",
            "Talker",
            "DiceRoll",
            "Disconnect",
            "SetIsWorldSaving",
            "SetServerPlaystyle",
            "SetQuietBackendErrorsReason",
            "TruncateSnapshots",
            "SendWorldRollbackRequestToServer",
            "SendWorldResetRequestToServer",
            "SendResumeRequestToServer",
            "DeserializeUserSession",
            "DeserializeUserSessionInClusterSlot",
            "SerializeUserSession",
            "SerializeWorldSession",
            "DeleteUserSession",
            "CallRPC",
            "CallClientRPC",
            "SendModRPCToServer",
            "SendModRPCToClient",
            "SendModRPCToShard",
            "StartVote",
            "Kick",
            "Ban",
            "SetAllowIncomingConnections",
            "SetDefaultServerIntention",
            "SystemMessage",
        ],
    )?;
    install_lua_const_stubs(
        lua,
        &net_tbl,
        &[
            "GetServerHasPassword",
            "GetServerHasPresentAdmin",
            "GetServerPVP",
            "GetDefaultClanOnly",
            "GetDefaultClanAdmins",
            "GetDefaultEncodeUserPath",
            "StartClient",
        ],
        "false",
    )?;
    install_lua_const_stubs(
        lua,
        &net_tbl,
        &[
            "GetServerDescription",
            "GetDefaultServerName",
            "GetDefaultServerDescription",
            "GetDefaultServerPassword",
            "GetDefaultServerLanguage",
            "GetDefaultGameMode",
            "GetServerPlaystyle",
            "GetWorldSessionFileInClusterSlot",
            "GetUserSessionFileInClusterSlot",
            "GetPlayerSaveLocationInClusterSlot",
        ],
        "\"\"",
    )?;

    export_lunar_singleton(
        lua,
        "ShardProxy",
        "TheShard",
        TheShardProxy {
            state: Rc::clone(state),
        },
        &["StartMigration", "SetSecondaryLoading"],
    )?;

    let empty_tbl_fn: mlua::Function = lua.load("return function() return {} end").eval()?;
    net_tbl.raw_set("ListSnapshots", empty_tbl_fn.clone())?;
    net_tbl.raw_set("ListSnapshotsInClusterSlot", empty_tbl_fn)?;
    let _ = net_tbl.raw_get::<Table>("_dummy");

    Ok(())
}
