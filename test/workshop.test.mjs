import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { gameContents } from '../scripts/paths.mjs';
import { auditWorkshopBundle, buildWorkshop } from '../scripts/build-workshop.mjs';
import { decodePngRgba, parseKtexHeader } from '../scripts/build-modicon.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

test('build-workshop emits a zero-HTTP standalone bundle with transparency headers and strict audit gate', async t => {
  const outDir = await mkdtemp(join(tmpdir(), 'constant-mind-workshop-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));

  const res = await buildWorkshop({ rootDir: project, outDir });
  assert.ok(res.strippedBlocks >= 18, `Expected >=18 stripped MCP blocks, got ${res.strippedBlocks}`);
  assert.ok(res.hasCompiledIcon, 'Workshop bundle must include compiled KTEX modicon.{tex,xml}');
  assert.ok(res.files.includes('modmain.lua'));
  assert.ok(res.files.includes('modinfo.lua'));
  assert.ok(res.files.includes('modicon.tex'));
  assert.ok(res.files.includes('modicon.xml'));
  assert.ok(res.files.includes('preview.jpg'));

  // Verify compiled KTEX modicon.tex matches Build 768999 header & bottom-up RGBA pixels of assets/workshop/modicon_256.png!
  const iconTex = readFileSync(join(outDir, 'modicon.tex'));
  const hdr = parseKtexHeader(iconTex);
  assert.equal(hdr.magic, 'KTEX');
  assert.equal(hdr.spec, 0xfffd2240);
  assert.equal(hdr.platform, 0);
  assert.equal(hdr.pixelFormat, 4);
  assert.equal(hdr.textureType, 1);
  assert.equal(hdr.numMips, 9);
  assert.equal(hdr.flags, 3);
  assert.equal(hdr.remainder, 0xfff);
  assert.deepEqual(hdr.mips[0], { width: 256, height: 256, pitch: 1024, size: 262144 });
  assert.deepEqual(hdr.mips[8], { width: 1, height: 1, pitch: 4, size: 4 });
  const srcPng = decodePngRgba(readFileSync(join(project, 'assets/workshop/modicon_256.png')));
  // Row 0 in KTEX (bottom-up) MUST equal row 255 in top-down PNG; row 255 in KTEX MUST equal row 0 in PNG!
  const ktexRow0 = iconTex.subarray(hdr.headerSize, hdr.headerSize + 4);
  const pngBottomRow0 = srcPng.rgba.subarray(255 * 256 * 4, 255 * 256 * 4 + 4);
  assert.deepEqual(Array.from(ktexRow0), Array.from(pngBottomRow0), 'KTEX row 0 must match bottom row of PNG');
  const ktexTopRow0 = iconTex.subarray(hdr.headerSize + 255 * 1024, hdr.headerSize + 255 * 1024 + 4);
  const pngTopRow0 = srcPng.rgba.subarray(0, 4);
  assert.deepEqual(Array.from(ktexTopRow0), Array.from(pngTopRow0), 'KTEX top row must match top row of PNG');
  assert.ok(res.files.includes('scripts/dst_mcp/catalog_data.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/ruins_actions.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/native_rl_host.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/native_rl_lua_runtime.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/boss_router.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/ui_map_oracle.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/ui_combat_hud.lua'));
  assert.ok(!res.files.includes('AGENTS.md'), 'Workshop bundle must exclude dev AGENTS.md');
  assert.ok(!res.files.includes('README.md'), 'Workshop bundle must exclude dev README.md');
  assert.ok(!res.files.includes('scripts/dst_mcp/combat.lua'), 'Retired combat.lua must never appear');
  assert.ok(!res.files.includes('scripts/dst_mcp/combat_host.lua'), 'Retired combat_host.lua must never appear');
  assert.ok(!res.files.includes('scripts/dst_mcp/ag_host.lua'), 'Retired ag_host.lua must never appear');

  const modmain = readFileSync(join(outDir, 'modmain.lua'), 'utf8');
  assert.match(modmain, /local MCP_BRIDGE_INCLUDED = false/);
  assert.equal(/QueryServer|127\.0\.0\.1|8766|8767|8768|8769|8771/.test(modmain), false, 'Workshop modmain must contain zero HTTP/port references');

  for (const wfile of [
    'scripts/dst_mcp/native_rl_overworld_weights.lua',
    'scripts/dst_mcp/native_rl_caves_weights.lua',
    'scripts/dst_mcp/native_rl_ag_weights.lua',
    'scripts/dst_mcp/map_unet_surface.lua',
    'scripts/dst_mcp/map_unet_caves.lua',
  ]) {
    const src = readFileSync(join(outDir, wfile), 'utf8');
    assert.match(src, /Constant Mind —/, `${wfile} must carry transparency header`);
    assert.match(src, /weights_sha256:\s*[0-9a-f]{16,64}/i, `${wfile} transparency header must cite weights_sha256`);
  }

  // Verify audit gate catches forbidden injections.
  await writeFile(join(outDir, 'scripts/dst_mcp/bad_inject.lua'), 'local x = "http://127.0.0.1:8766"\n');
  await assert.rejects(() => auditWorkshopBundle(outDir), /Workshop bundle audit failed/);
  await rm(join(outDir, 'scripts/dst_mcp/bad_inject.lua'));

  await writeFile(join(outDir, 'modinfo.lua'), readFileSync(join(outDir, 'modinfo.lua'), 'utf8') + '\n-- 15 Hz test\n');
  await assert.rejects(() => auditWorkshopBundle(outDir), /forbidden player-facing jargon/);
});

test('modinfo.lua validates in both DST modindex sandbox (EN & ZH) and empty env with Build 768999 metadata', () => {
  const modinfoSrc = readFileSync(join(project, 'mod/modinfo.lua'), 'utf8');
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    lua.lua_pushstring(L, to_luastring(modinfoSrc));
    lua.lua_setglobal(L, to_luastring('MODINFO_SRC'));
    const check = `
      -- 1. Empty env (strict mod-gameplay compatibility)
      local empty = {}
      assert(load(MODINFO_SRC, "@modinfo-empty", "t", empty))()
      assert(empty.name == "Constant Mind — Neural Map & Combat")
      assert(empty.version == "0.30.0")
      assert(empty.api_version == 10)
      assert(empty.dst_compatible == true)
      assert(empty.dont_starve_compatible == false)
      assert(empty.reign_of_giants_compatible == false)
      assert(empty.shipwrecked_compatible == false)
      assert(empty.hamlet_compatible == false)
      assert(empty.forge_compatible == false)
      assert(empty.gorge_compatible == false)
      assert(empty.client_only_mod == true)
      assert(empty.all_clients_require_mod == false)
      assert(empty.forumthread == "")
      assert(empty.priority == -10)
      assert(empty.icon_atlas == "modicon.xml")
      assert(empty.icon == "modicon.tex")

      local opts = {}
      for _, o in ipairs(empty.configuration_options) do
        if o.name and o.name ~= "" then opts[o.name] = o.default end
      end
      assert(opts.mod_profile == "full")
      assert(opts.map_overlay_default == true)
      assert(opts.map_corner_minimap == false)
      assert(opts.combat_passive_guard_default == false)
      assert(opts.combat_boss_auto_switch == true)
      assert(opts.key_settings == 111)
      assert(opts.key_fight == 114)
      assert(opts.key_clear == 118)
      assert(opts.key_evade == 120)
      assert(opts.key_passive_guard == 107)
      assert(opts.key_map_overlay == 110)

      -- 2. DST modindex.lua ZH-CN translation sandbox
      local zh = {
        folder_name = "constant_mind",
        locale = "zh",
        ChooseTranslationTable = function(tbl) return tbl.zh or tbl[1] end,
      }
      assert(load(MODINFO_SRC, "@modinfo-zh", "t", zh))()
      assert(zh.name:find("永恒心智", 1, true) ~= nil, "Expected ZH-CN localized mod name")
      MODINFO_OK = true
    `;
    const status = lauxlib.luaL_dostring(L, to_luastring(check));
    const err = status === 0 ? null : to_jsstring(lua.lua_tostring(L, -1));
    assert.equal(status, 0, `modinfo.lua check failed: ${err}`);
    lua.lua_getglobal(L, to_luastring('MODINFO_OK'));
    assert.equal(lua.lua_toboolean(L, -1), true);
  } finally {
    lua.lua_close(L);
  }
});

test('Dev-MCP mod/modmain.lua coexists cleanly with Workshop UI modules and keeps MCP exchange working', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform) ? gameContents() : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    t.skip('Installed DST scripts.zip not found');
    return;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: e => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(e.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');
  const devHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()
local clock, real_clock = 5, 50
local exchange_tick, watchdog_tick, postinit, ex_body, ex_cb = nil, nil, nil, nil, nil
local update_fns, cave_tag, mock_world_ents = {}, false, {}
local stop_all_controls_count = 0
local class_hooks, key_handlers = {}, {}
local function noop() end
local function mw(name)
  local w = {name = name or "W", children = {}, visible = true}
  function w:AddChild(c) c.parent = self; self.children[#self.children+1] = c; return c end
  function w:Show() self.visible = true end
  function w:Hide() self.visible = false end
  function w:SetPosition() end
  function w:GetPosition() return {Get = function() return 0, 0, 0 end} end
  function w:SetSize() end
  function w:SetScale() end
  function w:SetRotation() end
  function w:SetTint() end
  function w:SetColour() end
  function w:SetString() end
  function w:SetText(s) self._text = s end
  function w:SetFont() end
  function w:SetTextSize() end
  function w:SetTextColour() end
  function w:SetOnClick(fn) self._onclick = fn end
  function w:SetClickable() end
  function w:SetHAnchor() end
  function w:SetVAnchor() end
  function w:SetScaleMode() end
  function w:MoveToBack() end
  return w
end
local hud = mw("HUD")
hud.controls = {topright_root = mw("TR"), bottomright_root = mw("BR"), mapcontrols = {minimapBtn = mw("MB")}}
hud.HasInputFocus = function() return false end
hud.IsMapScreenOpen = function() return false end
G = {
  pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, next = next, print = noop,
  math = math, table = table, string = string, tostring = tostring, type = type,
  rawget = rawget, rawset = rawset, coroutine = coroutine, collectgarbage = collectgarbage,
  package = {loaded = {}}, load = load, loadstring = load, json = jsonenv,
  UIFONT = "talkingfont", ANCHOR_LEFT = 1, ANCHOR_BOTTOM = 2, SCALEMODE_PROPORTIONAL = 1,
  CONTROL_MOVE_UP = 1, CONTROL_MOVE_DOWN = 2, CONTROL_MOVE_LEFT = 3, CONTROL_MOVE_RIGHT = 4,
  MOUSEBUTTON_LEFT = 1000, MOUSEBUTTON_RIGHT = 1001,
  KEY_1 = 49, KEY_2 = 50,
  GetStaticTime = function() return clock end,
  GetTimeRealSeconds = function() return clock end,
  walltime = function() real_clock = real_clock + 0.001; return real_clock end,
  OnNetworkDisconnect = noop,
  TheFrontEnd = {GetActiveScreen = function() return hud end, overlayroot = mw("OR")},
  require = function(path)
    if path == "screens/redux/scrapbookdata" then return assert(load(DST_SCRAPBOOK_SOURCE))() end
    return function() return mw(path) end
  end,
  TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "dev-world" end},
  TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop, AddKeyHandler = function(_, fn) key_handlers[#key_handlers+1] = fn end},
  TheGlobalInstance = {
    components = {},
    AddComponent = function(self, n)
      self.components[n] = {
        AddOnUpdateFn = function(_, fn) update_fns[fn] = true end,
        RemoveOnUpdateFn = function(_, fn) update_fns[fn] = nil end,
      }
    end,
    DoStaticPeriodicTask = function(_, period, fn)
      if period == 0.25 then exchange_tick = fn elseif period == 0.1 then watchdog_tick = fn end
      return {Cancel = noop}
    end,
    DoStaticTaskInTime = function(_, _, fn) fn() end,
  },
  TheSim = {
    FindEntities = function() return mock_world_ents end,
    GetScreenSize = function() return 1280, 720 end,
    GetPersistentString = function(_, _, cb) cb(false, "") end,
    SetPersistentString = noop,
    QueryServer = function(_, url, cb, method, body)
      if url == "http://127.0.0.1:8771/health" and method == "GET" then
        if cb then cb('{"ok":true}', true, 200) end
        return
      end
      if url == "http://127.0.0.1:8771/act" and method == "POST" then
        return
      end
      assert(url == "http://127.0.0.1:8766/exchange", "Dev mode must still hit local MCP bridge, got " .. tostring(url))
      ex_body, ex_cb = body, cb
    end,
  },
  TheWorld = {
    state = {phase = "day", cavephase = "day", iscaveday = true, cycles = 0, time = 0.2, season = "autumn", isfullmoon = false},
    HasTag = function(_, tag) return tag == "cave" and cave_tag == true end,
    Map = {IsPassableAtPoint = function() return true end, IsVisualGroundAtPoint = function() return true end, IsOceanAtPoint = function() return false end, GetTileAtPoint = function() return 6 end, GetTileCenterPoint = function() return 2, 0, 2 end},
    GroundCreep = {OnCreep = function() return false end},
    GroundTiles = {},
  },
  RoadManager = {IsOnRoad = function() return false end},
  GROUND_ROADWAYS = {}, GROUND_NAMES = {}, INVERTED_WORLD_TILES = {[6] = "GRASS"},
  CanPrototypeRecipe = function() return true end, CanEntitySeeTarget = function() return true end,
  EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
  RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, AttackButton = 5},
  ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}, EQUIP = {code = 13}},
  AllRecipes = {}, SendRPCToServer = noop, Ents = {},
  ThePlayer = {
    GUID = 1, prefab = "wilson", HUD = hud,
    IsValid = function() return true end, GetDisplayName = function() return "Wilson" end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function() return 0.08 end,
    CanSeePointOnMiniMap = function() return true end,
    player_classified = {},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end},
    LightWatcher = {IsInLight = function() return true end, GetLightValue = function() return 1 end},
    IsInLight = function() return true end,
    components = {
      playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ClearActionHold = noop, RemoteStopAllControls = function() stop_all_controls_count = stop_all_controls_count + 1 end, RemoteStopWalking = noop, GetPlatformRelativePosition = function(_, x, z) return nil, x, z end},
      playeractionpicker = {GetLeftClickActions = function() return {} end, GetRightClickActions = function() return {} end, SortActionList = function() return {} end, GetInventoryActions = function() return {{action = G.ACTIONS.EQUIP}} end, GetEquippedActions = function() return {} end, GetSceneActions = function() return {} end, GetPointActions = function() return {} end},
      skilltreeupdater = {GetActivatedSkills = function() return {} end},
    },
    replica = {
      health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
      hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
      sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
      combat = {CanTarget = function() return true end},
      builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, CanBuild = function() return false end, HasIngredients = function() return false end, IsBuildBuffered = function() return false end, CanLearn = function() return true end, GetTechTrees = function() return {} end},
      inventory = {GetEquippedItem = function() return nil end, GetEquips = function() return {} end, GetItems = function() return {[1] = G.Ents[42]} end, GetOverflowContainer = function() return nil end, GetActiveItem = function() return nil end, GetNumSlots = function() return 15 end, IsFull = function() return false end, UseItemFromInvTile = noop},
    },
  },
}
G.Ents[42] = {
  GUID = 42, prefab = "axe",
  IsValid = function() return true end, HasTag = function() return false end,
  GetDisplayName = function() return "Axe" end,
  replica = {},
}
local srcs = {
  ["scripts/dst_mcp/control.lua"] = DEV_CONTROL,
  ["scripts/dst_mcp/catalog_data.lua"] = DEV_CATALOG_DATA,
  ["scripts/dst_mcp/ruins_actions.lua"] = DEV_RUINS_ACTIONS,
  ["scripts/dst_mcp/native_rl_host.lua"] = DEV_NATIVE_RL_HOST,
  ["scripts/dst_mcp/boss_router.lua"] = DEV_BOSS,
  ["scripts/dst_mcp/ui_map_oracle.lua"] = DEV_MAP,
  ["scripts/dst_mcp/ui_combat_hud.lua"] = DEV_HUD,
}
local env = {
  GLOBAL = G,
  AddGamePostInit = function(fn) postinit = fn end,
  AddClassPostConstruct = function(c, fn) class_hooks[c] = fn end,
  GetModConfigData = function(k) if k == "combat_backend" then return "http" end return nil end,
}
env.modimport = function(p) return assert(load(assert(srcs[p], p), "@" .. p, "t", env))() end
assert(load(DEV_MODMAIN, "@mod/modmain.lua", "t", env))()
postinit()
assert(exchange_tick ~= nil, "Dev-MCP modmain must still schedule 0.25s exchange()")
assert(class_hooks["screens/playerhud"] ~= nil and class_hooks["screens/mapscreen"] ~= nil)
class_hooks["screens/playerhud"](hud)
exchange_tick()
assert(ex_body ~= nil, "Dev-MCP exchange() must POST observation to local bridge")
local req = jsonenv.decode(ex_body)
assert(not req.observation.observation_failed, "Dev-MCP observe() must succeed cleanly")
ex_cb(jsonenv.encode_compliant({ack_seq = req.seq, control = {bridge_id = "dev", intent = "release"}}), true, 200)
watchdog_tick()

-- Regression 1: owner-scoped stop during a user HUD encounter must cancel an in-flight equip
-- action (both owner-tagged and ownerless!) without cancelling the user's HUD native_rl encounter.
local function roundtrip(reply)
  exchange_tick()
  local r = jsonenv.decode(ex_body)
  reply.ack_seq = r.seq
  ex_cb(jsonenv.encode_compliant(reply), true, 200)
  return r
end
local function find_res(results, id)
  for _, item in ipairs(results or {}) do
    if item.id == id then return item end
  end
  return nil
end

-- Case 1a: equip dispatched WITH owner_id="task-1", user starts HUD Evade (key X=120), scoped stop arrives.
roundtrip({
  control = {bridge_id = "dev", intent = "run", owner_id = "task-1", keep_defense = true},
  native_rl_mode = {active = false, ambush_armed = true},
  command = {id = "cmd-eq-owned", verb = "equip", owner_id = "task-1", args = {item_id = "42"}},
})
key_handlers[1](120, true) -- X starts user HUD Evade (origin = "hud")
local obs_hud = roundtrip({
  command = {id = "cmd-stop-owned", verb = "stop", owner_id = "task-1", args = {}},
})
assert(find_res(obs_hud.results, "cmd-eq-owned") == nil, "equip must still be in-flight before scoped stop")
assert(obs_hud.observation.native_rl.active == true, "HUD Evade must be active before scoped stop")
local after_stop_owned = roundtrip({})
local eq_owned_res = find_res(after_stop_owned.results, "cmd-eq-owned")
local stop_owned_res = find_res(after_stop_owned.results, "cmd-stop-owned")
assert(eq_owned_res and eq_owned_res.status == "cancelled", "scoped stop during HUD combat must cancel owned equip")
assert(stop_owned_res and stop_owned_res.status == "succeeded", "scoped stop must succeed")
assert(after_stop_owned.observation.native_rl.active == true, "scoped stop must preserve user HUD combat")
assert(after_stop_owned.observation.native_rl.ambush_armed == false, "scoped stop must clear ambush_armed")
assert(after_stop_owned.observation.local_control.owner_id == nil, "scoped stop must clear combat.owner_id")

-- Case 1b: start task-2 equip, then user starts HUD combat; an unrelated inactive owner's
-- stop must be rejected without cancelling task-2's equip, and task-2's own stop cancels it
-- while keeping HUD combat active!
roundtrip({native_rl_mode = {active = false, force_stop = true}})
roundtrip({
  control = {bridge_id = "dev", intent = "run", owner_id = "task-2", keep_defense = true},
  command = {id = "cmd-eq-task2", verb = "equip", owner_id = "task-2", args = {item_id = "42"}},
})
key_handlers[1](120, true) -- X starts user HUD Evade while task-2 equip is in flight
local obs_other = roundtrip({
  command = {id = "cmd-stop-wrong", verb = "stop", owner_id = "wrong-owner", args = {}},
})
assert(find_res(obs_other.results, "cmd-eq-task2") == nil, "task-2 equip must still be in-flight")
assert(obs_other.observation.native_rl.active == true, "HUD combat must be active")
local after_wrong = roundtrip({
  command = {id = "cmd-stop-task2", verb = "stop", owner_id = "task-2", args = {}},
})
local wrong_res = find_res(after_wrong.results, "cmd-stop-wrong")
assert(wrong_res and wrong_res.status == "cancelled", "inactive owner stop must be rejected")
assert(find_res(after_wrong.results, "cmd-eq-task2") == nil, "inactive owner stop must NOT cancel task-2 equip")
local after_stop_task2 = roundtrip({})
local eq_t2_res = find_res(after_stop_task2.results, "cmd-eq-task2")
assert(eq_t2_res and eq_t2_res.status == "cancelled", "task-2 scoped stop during HUD combat must cancel equip, got results=" .. jsonenv.encode_compliant(after_stop_task2.results) .. " err=" .. tostring(after_stop_task2.observation.last_error))
assert(after_stop_task2.observation.native_rl.active == true, "HUD combat must remain active after task-2 equip cancel")

-- Case 1b2: non-HUD equip owned by task-2 with a concurrent release intent + stale scoped stop
-- for a different owner MUST reject the stale stop and NOT cancel task-2's active equip!
roundtrip({native_rl_mode = {active = false, force_stop = true}})
roundtrip({
  control = {bridge_id = "dev", intent = "run", owner_id = "task-2", keep_defense = true},
  command = {id = "cmd-eq-release-guard", verb = "equip", owner_id = "task-2", args = {item_id = "42"}},
})
roundtrip({
  control = {bridge_id = "dev", intent = "release"},
  command = {id = "cmd-stale-stop-after-release", verb = "stop", owner_id = "stale-owner", args = {}},
})
local after_stale_rel = roundtrip({})
local stale_rel_res = find_res(after_stale_rel.results, "cmd-stale-stop-after-release")
assert(stale_rel_res and stale_rel_res.status == "cancelled", "stale scoped stop after release must be rejected")
assert(find_res(after_stale_rel.results, "cmd-eq-release-guard") == nil, "stale scoped stop after release must NOT cancel task-2 active equip")
assert(after_stale_rel.observation.local_control.owner_id == "task-2", "stale scoped stop with release intent must preserve task-2 ownership")
assert(after_stale_rel.observation.local_control.revoked_owner_id ~= "task-2", "stale scoped stop must not revoke task-2")
-- Clean up task-2's equip using task-2's own scoped stop
roundtrip({
  command = {id = "cmd-cleanup-task2", verb = "stop", owner_id = "task-2", args = {}},
})
local after_cleanup_t2 = roundtrip({})
local cleanup_eq_res = find_res(after_cleanup_t2.results, "cmd-eq-release-guard")
assert(cleanup_eq_res and cleanup_eq_res.status == "cancelled", "task-2 own stop must still cancel its active equip")

-- Case 1c: suspended cave debris dodge (combat.floor_escape) MUST be cleared by scoped stop
-- when preserving HUD combat, so defense_owns_movement does not deadlock future bridge commands!
roundtrip({native_rl_mode = {active = false, force_stop = true}})
cave_tag = true
local warn_shadow = {
  GUID = 99, prefab = "warningshadow",
  IsValid = function() return true end, HasTag = function() return false end,
  GetDisplayName = function() return "Warning" end,
  entity = {IsVisible = function() return true end},
  Transform = {GetWorldPosition = function() return 0.2, 0, 0.2 end, GetRotation = function() return 0 end},
  GetDistanceSqToInst = function() return 0.08 end,
  replica = {},
}
mock_world_ents = {warn_shadow}
roundtrip({
  control = {bridge_id = "dev", intent = "run", owner_id = "task-debris", keep_defense = true},
})
for fn in pairs(update_fns) do fn() end
local debris_obs = roundtrip({})
assert(
  not debris_obs.observation.observation_failed,
  "debris_obs observe() failed: " .. tostring(debris_obs.observation.last_error)
)
assert(
  debris_obs.observation.local_control.passage.defense_owns_movement == true,
  "falling debris warning must enter floor_escape and report defense_owns_movement=true"
)
key_handlers[1](120, true) -- User starts HUD Evade during debris dodge
roundtrip({
  command = {id = "cmd-stop-debris", verb = "stop", owner_id = "task-debris", args = {}},
})
local after_debris_stop = roundtrip({})
assert(after_debris_stop.observation.native_rl.active == true, "HUD combat must remain active after debris scoped stop")
assert(
  after_debris_stop.observation.local_control.passage.defense_owns_movement == false,
  "scoped stop preserving HUD combat must clear combat.floor_escape so defense_owns_movement returns false"
)
mock_world_ents = {}
cave_tag = false

-- Regression 2: bridge disarm AND failed init while Lag Compensation is ON must report
-- lag_compensation_not_confirmed_off rather than disarmed_by_bridge or generic init_failed!
roundtrip({native_rl_mode = {active = false, force_stop = true}})
local after_force = roundtrip({
  native_rl_mode = {active = true, backend = "http", activation_id = "act-lag-sync", task_mode = 0, url = "http://127.0.0.1:8771/act"},
})
assert(after_force.observation.native_rl.active == false, "force_stop must stop HUD combat")
local armed_obs = roundtrip({})
assert(armed_obs.observation.native_rl.active == true, "bridge activation must be active")
G.ThePlayer.components.playercontroller.locomotor = {} -- simulate Lag Compensation turned ON!
roundtrip({native_rl_mode = {active = false}})
local lag_obs = roundtrip({})
assert(lag_obs.observation.native_rl.active == false)
assert(lag_obs.observation.native_rl.last_receipt and lag_obs.observation.native_rl.last_receipt.activation_id == "act-lag-sync")
assert(
  lag_obs.observation.native_rl.last_receipt.handoff_reason == "lag_compensation_not_confirmed_off",
  "Expected lag_compensation_not_confirmed_off on disarm with locomotor~=nil, got " .. tostring(lag_obs.observation.native_rl.last_receipt.handoff_reason)
)
-- Also verify init-time Lag Compensation ON emits structured lag_compensation_not_confirmed_off!
roundtrip({
  native_rl_mode = {active = true, backend = "http", activation_id = "act-lag-init", task_mode = 0, url = "http://127.0.0.1:8771/act"},
})
local lag_init_obs = roundtrip({})
G.ThePlayer.components.playercontroller.locomotor = nil
assert(lag_init_obs.observation.native_rl.active == false)
assert(lag_init_obs.observation.native_rl.revoked_activation_id == "act-lag-init")
assert(lag_init_obs.observation.native_rl.revoked_status == "failed")
assert(
  lag_init_obs.observation.native_rl.last_receipt
    and lag_init_obs.observation.native_rl.last_receipt.activation_id == "act-lag-init"
    and lag_init_obs.observation.native_rl.last_receipt.handoff_reason == "lag_compensation_not_confirmed_off",
  "Expected structured lag_compensation_not_confirmed_off on init with locomotor~=nil, got "
    .. tostring(lag_init_obs.observation.native_rl.last_receipt and lag_init_obs.observation.native_rl.last_receipt.handoff_reason)
)

-- Regression 3: clicking the HUD Stop button must immediately stop native_rl, clear ambush_armed,
-- AND cancel suspended native work + revoke combat.owner_id directly on the client!
local function find_btn_by_text(root, label)
  if root._text == label and root._onclick then return root end
  for _, ch in ipairs(root.children or {}) do
    local found = find_btn_by_text(ch, label)
    if found then return found end
  end
  return nil
end
local stop_btn = find_btn_by_text(hud.controls.topright_root, "Stop")
assert(stop_btn ~= nil, "HUD Stop button must exist")
roundtrip({
  control = {bridge_id = "dev", intent = "run", owner_id = "task-hudstop", keep_defense = true},
  native_rl_mode = {active = true, backend = "http", activation_id = "act-hudstop", ambush_armed = true, task_mode = 0, url = "http://127.0.0.1:8771/act"},
})
-- Start an equip while active bridge RL is off, then arm bridge RL and click HUD Stop!
roundtrip({native_rl_mode = {active = false, force_stop = true}})
roundtrip({
  control = {bridge_id = "dev", intent = "run", owner_id = "task-hudstop", keep_defense = true},
  native_rl_mode = {active = false, ambush_armed = true},
  command = {id = "cmd-eq-hudstop", verb = "equip", owner_id = "task-hudstop", args = {item_id = "42"}},
})
roundtrip({
  native_rl_mode = {active = true, backend = "http", activation_id = "act-hudstop-2", ambush_armed = true, task_mode = 0, url = "http://127.0.0.1:8771/act"},
})
stop_btn._onclick()
local after_hud_stop = roundtrip({})
local hudstop_eq_res = find_res(after_hud_stop.results, "cmd-eq-hudstop")
assert(hudstop_eq_res and hudstop_eq_res.status == "cancelled", "HUD Stop button must directly cancel suspended client work")
assert(after_hud_stop.observation.native_rl.active == false, "HUD Stop button must stop active native_rl")
assert(after_hud_stop.observation.native_rl.ambush_armed == false, "HUD Stop button must disarm ambush_armed")
assert(
  after_hud_stop.observation.native_rl.last_receipt
    and after_hud_stop.observation.native_rl.last_receipt.handoff_reason == "stopped_by_hud",
  "HUD Stop button must record stopped_by_hud receipt"
)
assert(after_hud_stop.observation.local_control.owner_id == nil, "HUD Stop button must clear combat.owner_id")
assert(after_hud_stop.observation.local_control.revoked_owner_id == "task-hudstop", "HUD Stop button must revoke combat owner")

-- Regression 3b: guard-only HUD Stop (ambush_armed=true, active=false, no combat owner)
-- must preserve any prior completed_bridge_receipt, increment guard_stop_seq, AND resist an
-- in-flight bridge reply still repeating ambush_armed=true until the bridge sends ack_guard_stop_seq!
local cur_gs = after_hud_stop.observation.native_rl.guard_stop_seq or 0
roundtrip({native_rl_mode = {active = false, ambush_armed = false, ack_guard_stop_seq = cur_gs}})
-- First create a completed bridge receipt (act-preserve-me) so we prove guard-only stop preserves it!
roundtrip({native_rl_mode = {active = true, backend = "http", activation_id = "act-preserve-me", ambush_armed = true, ack_guard_stop_seq = cur_gs, task_mode = 0, url = "http://127.0.0.1:8771/act"}})
roundtrip({native_rl_mode = {active = false, ambush_armed = true, ack_guard_stop_seq = cur_gs}})
local guard_armed_obs = roundtrip({})
assert(guard_armed_obs.observation.native_rl.ambush_armed == true, "guard must be armed before guard-only HUD Stop")
assert(guard_armed_obs.observation.native_rl.completed_bridge_receipt.activation_id == "act-preserve-me")
local prev_guard_seq = guard_armed_obs.observation.native_rl.guard_stop_seq or 0
stop_btn._onclick()
-- Simulate an in-flight heartbeat that still carries old ack_guard_stop_seq and ambush_armed=true!
local guard_stop_obs = roundtrip({native_rl_mode = {active = false, ambush_armed = true, ack_guard_stop_seq = prev_guard_seq}})
assert(guard_stop_obs.observation.native_rl.ambush_armed == false, "guard-only HUD Stop must clear ambush_armed")
assert(
  (guard_stop_obs.observation.native_rl.guard_stop_seq or 0) == prev_guard_seq + 1
    and guard_stop_obs.observation.native_rl.guard_stop_reason == "stopped_by_hud",
  "guard-only HUD Stop must increment guard_stop_seq with stopped_by_hud"
)
assert(
  guard_stop_obs.observation.native_rl.completed_bridge_receipt
    and guard_stop_obs.observation.native_rl.completed_bridge_receipt.activation_id == "act-preserve-me",
  "guard-only HUD Stop must NOT overwrite prior completed_bridge_receipt"
)
local ack_seq = guard_stop_obs.observation.native_rl.guard_stop_seq
local after_inflight = roundtrip({native_rl_mode = {active = false, ambush_armed = false, ack_guard_stop_seq = ack_seq}})
assert(after_inflight.observation.native_rl.ambush_armed == false, "in-flight ambush_armed=true must NOT re-arm guard after HUD Stop")
-- Even if the user presses HUD Stop while the guard is ALREADY OFF AND the clearing response
-- was lost, a subsequent deliberate arm carrying the acknowledged guard_stop_seq MUST succeed!
stop_btn._onclick()
local idle_stop_obs = roundtrip({})
local idle_ack = idle_stop_obs.observation.native_rl.guard_stop_seq
assert(idle_ack == ack_seq + 1, "idle HUD Stop when guard is off must still advance guard_stop_seq")
roundtrip({native_rl_mode = {active = false, ambush_armed = true, ack_guard_stop_seq = idle_ack}})
local rearmed_obs = roundtrip({})
assert(rearmed_obs.observation.native_rl.ambush_armed == true, "deliberate re-arm carrying ack_guard_stop_seq must succeed even without an intermediate false reply")

-- Regression 3c: HUD-only combat (no bridge owner!) stopped via Stop button MUST release buffered
-- controls ONCE (stop_player -> RemoteStopAllControls) AND increment guard_stop_seq if guard was armed!
key_handlers[1](120, true) -- X starts HUD Evade (origin = "hud", no combat owner)
local hud_only_obs = roundtrip({})
assert(hud_only_obs.observation.native_rl.active == true)
local prev_seq_c = hud_only_obs.observation.native_rl.guard_stop_seq or 0
local before_hud_only_stops = stop_all_controls_count
stop_btn._onclick()
assert(stop_all_controls_count == before_hud_only_stops + 1, "HUD-only stop must call stop_player() once to release buffered actions, got delta=" .. tostring(stop_all_controls_count - before_hud_only_stops))
local after_hud_only = roundtrip({})
assert(after_hud_only.observation.native_rl.active == false)
assert(after_hud_only.observation.native_rl.ambush_armed == false)
assert((after_hud_only.observation.native_rl.guard_stop_seq or 0) == prev_seq_c + 1, "HUD-origin stop with armed guard must increment guard_stop_seq")

-- Regression 3d: after HUD Stop, an in-flight bridge response carrying a brand-new active=true
-- activation with an unacknowledged ack_guard_stop_seq MUST be rejected until the bridge
-- acknowledges guard_stop_seq, while deliberate local HUD actions still succeed immediately!
local unack_seq = prev_seq_c
local cur_seq_d = after_hud_only.observation.native_rl.guard_stop_seq
local stale_act_obs = roundtrip({
  native_rl_mode = {
    active = true,
    backend = "http",
    activation_id = "act-stale-after-hud-stop",
    ambush_armed = true,
    ack_guard_stop_seq = unack_seq,
    task_mode = 0,
    url = "http://127.0.0.1:8771/act",
  },
})
assert(stale_act_obs.observation.native_rl.active == false, "unacknowledged bridge active=true after HUD Stop must be rejected")
assert(stale_act_obs.observation.native_rl.ambush_armed == false, "unacknowledged bridge ambush_armed=true after HUD Stop must remain suppressed")
-- Deliberate local HUD action (Evade) must still work immediately even before bridge ack,
-- and stopping/toggling local guard must not unmask another stale unacknowledged bridge activation!
key_handlers[1](120, true) -- X starts local HUD Evade
local local_after_stop = roundtrip({})
assert(local_after_stop.observation.native_rl.active == true, "local HUD combat must still start immediately after HUD Stop")
-- Another stale bridge activation with old ack_guard_stop_seq must NOT hijack or re-arm
stop_btn._onclick()
local stop_d2 = roundtrip({})
local seq_d2 = stop_d2.observation.native_rl.guard_stop_seq
assert(seq_d2 == cur_seq_d + 1)

-- Regression 3e: while HUD Stop (seq_d2) is unacknowledged by the bridge, an in-flight bridge
-- response carrying control.intent="run" (assigning a new owner) AND a gameplay command (e.g. equip)
-- MUST NOT reacquire combat.owner_id or execute the command; it must cancel the command while
-- still acknowledging sent results and permitting explicit stop commands!
local stale_gp_res = roundtrip({
  control = { bridge_id = "dev", owner_id = "task-inflight-after-stop", intent = "run", keep_defense = true },
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = cur_seq_d },
  command = { id = "cmd-inflight-equip", owner_id = "task-inflight-after-stop", verb = "equip", args = { item_id = "999" } },
})
local after_stale_gp = roundtrip({
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = cur_seq_d },
})
assert(after_stale_gp.observation.local_control.owner_id == nil, "unacknowledged response after HUD Stop must NOT assign combat.owner_id")
assert(after_stale_gp.observation.active_command == nil, "unacknowledged response after HUD Stop must NOT start equip command")
local saw_cancelled_equip = false
for _, r in ipairs(after_stale_gp.results or {}) do
  if r.id == "cmd-inflight-equip" and r.status == "cancelled" then saw_cancelled_equip = true end
end
assert(saw_cancelled_equip, "unacknowledged gameplay command after HUD Stop must report cancelled result")
-- Explicit stop command must STILL execute even while guard_stop_seq is unacknowledged:
roundtrip({
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = cur_seq_d },
  command = { id = "cmd-explicit-stop-during-unack", verb = "stop", args = {} },
})
local after_explicit_stop = roundtrip({
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = cur_seq_d },
})
local saw_explicit_stop_ok = false
for _, r in ipairs(after_explicit_stop.results or {}) do
  if r.id == "cmd-explicit-stop-during-unack" and r.status == "succeeded" then saw_explicit_stop_ok = true end
end
assert(saw_explicit_stop_ok, "explicit stop command must still succeed while guard_stop_seq is unacknowledged")

-- Once the bridge echoes ack_guard_stop_seq == seq_d2, fresh bridge control & activations MUST work!
roundtrip({
  control = { bridge_id = "dev", owner_id = "task-after-ack", intent = "run", keep_defense = false },
  native_rl_mode = {
    active = true,
    backend = "http",
    activation_id = "act-fresh-after-ack",
    ambush_armed = false,
    ack_guard_stop_seq = seq_d2,
    task_mode = 0,
    url = "http://127.0.0.1:8771/act",
  },
})
local fresh_act_obs = roundtrip({})
assert(fresh_act_obs.observation.native_rl.active == true, "bridge activation carrying ack_guard_stop_seq >= guard_stop_seq must start cleanly")
assert(fresh_act_obs.observation.native_rl.activation_id == "act-fresh-after-ack")
assert(fresh_act_obs.observation.local_control.owner_id == "task-after-ack", "bridge control carrying ack_guard_stop_seq >= guard_stop_seq must acquire ownership")

-- Regression 3f: idle manual gameplay input (WASD while native_rl.active=false, ambush_armed=false,
-- combat.owner_id=nil) MUST bump guard_stop_seq / guard_suppressed_seq so a delayed in-flight
-- bridge activation carrying the pre-input ack_guard_stop_seq is REJECTED instead of starting
-- over human gameplay input! Once acknowledged, a subsequent activation MUST succeed.
roundtrip({
  control = { bridge_id = "dev", owner_id = nil, intent = "release", keep_defense = false },
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = seq_d2 },
})
local idle_before_wasd = roundtrip({
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = seq_d2 },
})
assert(idle_before_wasd.observation.native_rl.active == false)
assert(idle_before_wasd.observation.native_rl.ambush_armed == false)
assert(idle_before_wasd.observation.local_control.owner_id == nil)
local seq_before_wasd = idle_before_wasd.observation.native_rl.guard_stop_seq or 0

-- Player presses W while idle, right before a delayed bridge activation arrives!
G.TheInput:OnControl(G.CONTROL_MOVE_UP, true)
local delayed_after_wasd = roundtrip({
  native_rl_mode = {
    active = true,
    backend = "http",
    activation_id = "act-delayed-over-idle-wasd",
    ambush_armed = true,
    ack_guard_stop_seq = seq_before_wasd,
    task_mode = 0,
    url = "http://127.0.0.1:8771/act",
  },
})
assert(delayed_after_wasd.observation.native_rl.guard_stop_seq == seq_before_wasd + 1, "idle manual WASD must advance guard_stop_seq")
assert(delayed_after_wasd.observation.native_rl.guard_stop_reason == "revoked", "idle manual WASD must tag guard_stop_reason=revoked")
local after_delayed_wasd = roundtrip({
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = seq_before_wasd },
})
assert(after_delayed_wasd.observation.native_rl.active == false, "delayed bridge activation carrying pre-WASD ack_guard_stop_seq must be rejected")
assert(after_delayed_wasd.observation.native_rl.ambush_armed == false, "delayed bridge ambush_armed carrying pre-WASD ack_guard_stop_seq must be rejected")

-- Once bridge acknowledges the manual-input guard_stop_seq, a new deliberate activation succeeds!
local seq_after_wasd = delayed_after_wasd.observation.native_rl.guard_stop_seq
roundtrip({
  native_rl_mode = {
    active = true,
    backend = "http",
    activation_id = "act-fresh-after-idle-wasd-ack",
    ambush_armed = false,
    ack_guard_stop_seq = seq_after_wasd,
    task_mode = 0,
    url = "http://127.0.0.1:8771/act",
  },
})
local recovered_after_wasd = roundtrip({})
assert(recovered_after_wasd.observation.native_rl.active == true, "new bridge activation carrying ack_guard_stop_seq after idle WASD must succeed")
assert(recovered_after_wasd.observation.native_rl.activation_id == "act-fresh-after-idle-wasd-ack")

-- Regression 3g: while idle, an in-flight bridge activation arrives AFTER the operator starts a
-- newer local HUD encounter (origin="hud"): native_rl.sync MUST reject the delayed bridge grant
-- BEFORE mutating ambush_armed or guard config, preserving the HUD encounter undisturbed!
roundtrip({
  native_rl_mode = { active = false, ambush_armed = true, ack_guard_stop_seq = seq_after_wasd, backend = "lua", hz = 10 },
})
local idle_before_hud = roundtrip({})
assert(idle_before_hud.observation.native_rl.active == false)
assert(idle_before_hud.observation.native_rl.ambush_armed == true)
-- Operator starts HUD Evade (origin="hud") before delayed bridge grant arrives!
key_handlers[1](120, true) -- X starts HUD Evade
local hud_evade_obs = roundtrip({
  native_rl_mode = {
    active = true,
    origin = "bridge",
    backend = "http",
    activation_id = "act-delayed-bridge-over-hud",
    ambush_armed = false,
    ack_guard_stop_seq = seq_after_wasd,
    task_mode = 0,
    hz = 20,
    url = "http://127.0.0.1:8771/act",
  },
})
local after_delayed_over_hud = roundtrip({})
assert(after_delayed_over_hud.observation.native_rl.active == true, "HUD encounter must remain active when delayed bridge grant arrives")
assert(after_delayed_over_hud.observation.native_rl.origin == "hud", "HUD encounter origin must be preserved")
assert(after_delayed_over_hud.observation.native_rl.activation_id ~= "act-delayed-bridge-over-hud", "delayed bridge activation must NOT replace active HUD encounter")
assert(after_delayed_over_hud.observation.native_rl.ambush_armed == true, "rejected delayed bridge grant must NOT mutate ambush_armed")
assert(after_delayed_over_hud.observation.native_rl.last_receipt == nil or after_delayed_over_hud.observation.native_rl.last_receipt.handoff_reason ~= "rearmed", "rejected delayed bridge grant must NOT stop HUD encounter with rearmed")

-- Regression 3h: idle-only bridge grant (require_idle=true) arriving after a local Passive Guard
-- ambush (origin="ambush") has started MUST be rejected without replacing the ambush encounter!
stop_btn._onclick()
local stop_h = roundtrip({})
local seq_h = stop_h.observation.native_rl.guard_stop_seq
roundtrip({
  native_rl_mode = { active = false, ambush_armed = true, ack_guard_stop_seq = seq_h, backend = "lua", hz = 10 },
})
-- Trigger a local ambush encounter (origin="ambush") directly via native_rl.sync as check_ambush does:
local ambush_obs = roundtrip({
  native_rl_mode = {
    active = true,
    origin = "ambush",
    backend = "http",
    url = "http://127.0.0.1:8771/act",
    activation_id = "nrl-guard-ambush-3h",
    ambush_armed = true,
    task_mode = 0,
  },
})
local running_ambush = roundtrip({})
assert(running_ambush.observation.native_rl.active == true and running_ambush.observation.native_rl.origin == "ambush")
-- In-flight bridge trial grant carrying require_idle=true arrives while ambush is running:
roundtrip({
  native_rl_mode = {
    active = true,
    origin = "bridge",
    require_idle = true,
    backend = "http",
    activation_id = "act-trial-over-ambush",
    ambush_armed = false,
    ack_guard_stop_seq = seq_h,
    task_mode = 0,
    url = "http://127.0.0.1:8771/act",
  },
})
local after_idle_grant = roundtrip({})
assert(after_idle_grant.observation.native_rl.active == true, "ambush encounter must stay active on require_idle bridge grant")
assert(after_idle_grant.observation.native_rl.origin == "ambush", "ambush origin must be preserved")
assert(after_idle_grant.observation.native_rl.activation_id == "nrl-guard-ambush-3h", "require_idle bridge grant must NOT replace newly started ambush")
assert(after_idle_grant.observation.native_rl.ambush_armed == true, "rejected require_idle grant must NOT clear ambush_armed")

DEV_COEXIST_OK = true
`;
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    for (const [n, v] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DEV_MODMAIN', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['DEV_CONTROL', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DEV_CATALOG_DATA', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DEV_RUINS_ACTIONS', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DEV_NATIVE_RL_HOST', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8')],
      ['DEV_BOSS', readFileSync(join(project, 'mod/scripts/dst_mcp/boss_router.lua'), 'utf8')],
      ['DEV_MAP', readFileSync(join(project, 'mod/scripts/dst_mcp/ui_map_oracle.lua'), 'utf8')],
      ['DEV_HUD', readFileSync(join(project, 'mod/scripts/dst_mcp/ui_combat_hud.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(L, to_luastring(v));
      lua.lua_setglobal(L, to_luastring(n));
    }
    const st = lauxlib.luaL_dostring(L, to_luastring(devHarness));
    const err = st === 0 ? null : to_jsstring(lua.lua_tostring(L, -1));
    assert.equal(st, 0, `Dev-MCP coexistence test failed: ${err}`);
    lua.lua_getglobal(L, to_luastring('DEV_COEXIST_OK'));
    assert.equal(lua.lua_toboolean(L, -1), true);
  } finally {
    lua.lua_close(L);
  }

  // Regression: if native_rl_host.lua fails to load, HUD Stop fallback must still publish
  // guard_stop_seq and clear guard_suppressed_seq once the bridge echoes ack_guard_stop_seq
  // so subsequent gameplay commands are NOT permanently cancelled.
  const fallbackHarness = devHarness.slice(0, devHarness.indexOf('-- Regression 1:')) + `
local function roundtrip(reply)
  exchange_tick()
  local r = jsonenv.decode(ex_body)
  reply.ack_seq = r.seq
  ex_cb(jsonenv.encode_compliant(reply), true, 200)
  watchdog_tick()
  return r
end
local function find_btn(root, text)
  if root._text == text then return root end
  for _, c in ipairs(root.children or {}) do
    local hit = find_btn(c, text)
    if hit then return hit end
  end
  return nil
end
local stop_btn = assert(find_btn(hud.controls.topright_root, "Stop"), "HUD Stop button must mount even without native_rl_host")
stop_btn._onclick()
local obs_after_stop = roundtrip({})
assert(obs_after_stop.observation.native_rl.guard_stop_seq == 1, "observe() fallback must publish guard_stop_seq when native_rl_host failed to load")
assert(obs_after_stop.observation.native_rl.guard_stop_reason == "stopped_by_hud")

-- Unacknowledged command while ack_guard_stop_seq < 1 must be cancelled:
roundtrip({
  control = { bridge_id = "dev", owner_id = "task-unacked-fb", intent = "run", keep_defense = false },
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = 0 },
  command = { id = "cmd-unacked-fb", owner_id = "task-unacked-fb", verb = "equip", args = { item_id = "42" } },
})
local obs_unacked = roundtrip({
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = 0 },
})
assert(obs_unacked.observation.local_control.owner_id == nil, "unacknowledged control must be rejected before ack")
local saw_cancel = false
for _, res in ipairs(obs_unacked.results or {}) do
  if res.id == "cmd-unacked-fb" and res.status == "cancelled" then saw_cancel = true end
end
assert(saw_cancel, "unacknowledged command must be cancelled before ack")

-- Once bridge acknowledges ack_guard_stop_seq == 1, guard_suppressed_seq must clear and
-- subsequent ownership + gameplay commands MUST NOT be suppressed!
roundtrip({
  control = { bridge_id = "dev", owner_id = "task-recovered-fb", intent = "run", keep_defense = false },
  native_rl_mode = { active = false, ambush_armed = false, ack_guard_stop_seq = 1 },
  command = { id = "cmd-recovered-fb", owner_id = "task-recovered-fb", verb = "equip", args = { item_id = "42" } },
})
local obs_recovered = roundtrip({})
assert(obs_recovered.observation.local_control.owner_id == "task-recovered-fb", "bridge ownership must recover after ack_guard_stop_seq without native_rl_host")
for _, res in ipairs(obs_recovered.results or {}) do
  assert(not (res.id == "cmd-recovered-fb" and res.status == "cancelled"), "gameplay command after ack_guard_stop_seq must not be cancelled when native_rl_host failed to load")
end
assert(obs_recovered.observation.active_command ~= nil and obs_recovered.observation.active_command.id == "cmd-recovered-fb", "gameplay command after ack_guard_stop_seq must execute normally when native_rl_host failed to load")
FALLBACK_RECOVERY_OK = true
`;
  const L2 = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L2);
  try {
    for (const [n, v] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DEV_MODMAIN', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['DEV_CONTROL', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DEV_CATALOG_DATA', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DEV_RUINS_ACTIONS', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DEV_NATIVE_RL_HOST', 'error("simulated native_rl_host load failure")'],
      ['DEV_BOSS', readFileSync(join(project, 'mod/scripts/dst_mcp/boss_router.lua'), 'utf8')],
      ['DEV_MAP', readFileSync(join(project, 'mod/scripts/dst_mcp/ui_map_oracle.lua'), 'utf8')],
      ['DEV_HUD', readFileSync(join(project, 'mod/scripts/dst_mcp/ui_combat_hud.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(L2, to_luastring(v));
      lua.lua_setglobal(L2, to_luastring(n));
    }
    const st2 = lauxlib.luaL_dostring(L2, to_luastring(fallbackHarness));
    const err2 = st2 === 0 ? null : to_jsstring(lua.lua_tostring(L2, -1));
    assert.equal(st2, 0, `Fallback HUD Stop recovery test failed: ${err2}`);
    lua.lua_getglobal(L2, to_luastring('FALLBACK_RECOVERY_OK'));
    assert.equal(lua.lua_toboolean(L2, -1), true);
  } finally {
    lua.lua_close(L2);
  }
});

test('Standalone Workshop bundle runs full Map Oracle + Boss Router + Combat HUD + Quick Settings under strict DST CreateEnvironment with ZERO QueryServer calls', async t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform) ? gameContents() : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    t.skip('Installed DST scripts.zip not found');
    return;
  }

  const outDir = await mkdtemp(join(tmpdir(), 'constant-mind-sandbox-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));
  await buildWorkshop({ rootDir: project, outDir });

  const entries = unzipSync(readFileSync(archive), {
    filter: e => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(e.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const harness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 10.0, 100.0
local frame_tick, watchdog_tick, combat_task, rl_task = nil, nil, nil, nil
local postinit = nil
local class_hooks = {}
local key_handlers = {}
local sent_rpcs = {}
local persistent_store = {}
local hovered_world_ent = nil
local hovered_hud_widget = nil
local current_screen = nil
local pushed_screens = {}
local is_paused = false
local has_input_focus = false
local text_processor = nil
local is_cave = true
local minimap_visible = false
local minimap_zoom = 1.0
local minimap_handle = "HANDLE_MM_1"
local other_minimap_mod = false
local rmb_down = false
local cursor_pos = {x = 0, y = 0}
local indicator_calls = {}
local map_zoom_pressed = false
local map_update_saw_zoom = false
local function noop() end

-- Minimal Widget / Image / Text / ImageButton / Screen mock matching DST Build 768999 API
local function make_widget(kind, name)
    local w = {
        _kind = kind,
        name = name or kind,
        children = {},
        visible = true,
        clickable = true,
        focus = false,
        x = 0, y = 0, z = 0,
        w = 10, h = 10, rot = 0,
        scale_on_focus = true,
        forced_size = nil,
        world_scale = {x = 0.5, y = 0.5},
        tint = {1, 1, 1, 1},
        text = "",
    }
    w.inst = {ImageWidget = {SetTextureHandle = function(self, h) self._handle = h; w.w = 64; w.h = 64 end}}
    function w:AddChild(child) child.parent = self; self.children[#self.children + 1] = child; return child end
    function w:Show() self.visible = true end
    function w:Hide() self.visible = false end
    function w:SetPosition(x, y, z) self.x, self.y, self.z = x or 0, y or 0, z or 0 end
    function w:GetPosition() return {x = self.x, y = self.y, z = self.z, Get = function() return self.x, self.y, self.z end} end
    function w:GetWorldScale() return self.world_scale end
    function w:SetSize(ww, hh) self.w, self.h = ww, hh end
    function w:ForceImageSize(ww, hh) self.forced_size = {ww, hh}; self.w, self.h = ww, hh end
    function w:SetImageNormalColour(r, g, b, a) self.normal_colour = {r, g, b, a} end
    function w:SetImageFocusColour(r, g, b, a) self.focus_colour = {r, g, b, a} end
    function w:SetScale(sx, sy) self.sx, self.sy = sx, sy or sx end
    function w:SetRotation(r) self.rot = r end
    function w:SetTint(r, g, b, a) self.tint = {r, g, b, a} end
    function w:SetColour(r, g, b, a) self.colour = {r, g, b, a} end
    function w:SetString(s) self.text = tostring(s) end
    function w:SetText(s) self.text = tostring(s) end
    function w:SetFont() end
    function w:SetTextSize() end
    function w:SetTextColour() end
    function w:SetOnClick(fn) self._on_click = fn end
    function w:SetClickable(c) self.clickable = c end
    function w:SetHAnchor() end
    function w:SetVAnchor() end
    function w:SetScaleMode() end
    function w:SetBlendMode() end
    function w:MoveToBack()
        if not self.parent then return end
        local list = self.parent.children
        for i = 1, #list do
            if list[i] == self then
                table.remove(list, i)
                table.insert(list, 1, self)
                break
            end
        end
    end
    function w:MoveToFront()
        if not self.parent then return end
        local list = self.parent.children
        for i = 1, #list do
            if list[i] == self then
                table.remove(list, i)
                list[#list + 1] = self
                break
            end
        end
    end
    return w
end

local function make_mob(guid, prefab, x, z, targeting_player)
    return {
        GUID = guid, prefab = prefab,
        Network = {},
        IsValid = function() return true end,
        HasTag = function(_, tag)
            if tag == "hostile" or tag == "monster" or tag == "_combat" then return true end
            if prefab == "minotaur" and tag == "epic" then return true end
            return false
        end,
        entity = {IsVisible = function() return true end},
        Transform = {GetWorldPosition = function() return x, 0, z end, GetRotation = function() return 180 end},
        AnimState = {IsCurrentAnimation = function(_, a) return a == "idle" end, GetCurrentAnimationFrame = function() return 3 end, GetCurrentAnimationLength = function() return 1 end},
        replica = {combat = {GetTarget = function() return targeting_player and G.ThePlayer or nil end}},
        Physics = {GetRadius = function() return prefab == "minotaur" and 2.2 or 0.5 end},
        GetPhysicsRadius = function() return prefab == "minotaur" and 2.2 or 0.5 end,
    }
end

local spider = make_mob(701, "spider", 5, 0, true)
local minotaur = make_mob(702, "minotaur", 14, 0, false)
local chester = {
    GUID = 704, prefab = "chester",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "companion" or tag == "_combat" end,
    entity = {IsVisible = function() return true end},
    Transform = {GetWorldPosition = function() return 3, 0, 0 end, GetRotation = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
    GetPhysicsRadius = function() return 0.5 end,
}
local altar = {
    GUID = 703, prefab = "ancient_altar",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end},
    Transform = {GetWorldPosition = function() return 10, 0, 10 end},
    GetPhysicsRadius = function() return 1.0 end,
}
local world_ents = {spider}
local hambat = {GUID = 501, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 80 end}}}}}
local hat = {GUID = 502, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 90 end}}}}}
local lantern = {GUID = 503, prefab = "lantern", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 85 end}}}}}

G = {
    pcall = pcall, error = error, tonumber = tonumber,
    pairs = pairs, ipairs = ipairs, print = function() end,
    math = math, table = table, string = string, tostring = tostring, type = type,
    rawget = rawget, rawset = rawset, coroutine = coroutine, collectgarbage = collectgarbage,
    package = {loaded = {}},
    load = load, loadstring = load,
    json = jsonenv,
    UIFONT = "talkingfont", BODYTEXTFONT = "talkingfont",
    ANCHOR_MIDDLE = 0, ANCHOR_LEFT = 1, ANCHOR_TOP = 1, ANCHOR_BOTTOM = 2,
    SCALEMODE_PROPORTIONAL = 2, SCALEMODE_FILLSCREEN = 1,
    BLENDMODE = {Additive = 1},
    FRAMES = 1 / 30,
    CONTROL_MOVE_UP = 1, CONTROL_MOVE_DOWN = 2, CONTROL_MOVE_LEFT = 3, CONTROL_MOVE_RIGHT = 4,
    CONTROL_PRIMARY = 5, CONTROL_SECONDARY = 6, CONTROL_ZOOM_IN = 9, CONTROL_ZOOM_OUT = 10,
    CONTROL_MAP_ZOOM_IN = 60, CONTROL_MAP_ZOOM_OUT = 61,
    CONTROL_ATTACK = 30,
    MOUSEBUTTON_LEFT = 1000, MOUSEBUTTON_RIGHT = 1001,
    MOUSEBUTTON_SCROLLUP = 1003, MOUSEBUTTON_SCROLLDOWN = 1004,
    KEY_1 = 49, KEY_2 = 50, KEY_3 = 51, KEY_4 = 52, KEY_5 = 53, KEY_6 = 54, KEY_7 = 55, KEY_8 = 56, KEY_9 = 57, KEY_0 = 48,
    KEY_ESCAPE = 27, KEY_BACKSPACE = 8, KEY_DELETE = 127,
    STRINGS = {UI = {CONTROLSSCREEN = {INPUTS = {[1] = {[106] = "J", [114] = "R", [111] = "O", [119] = "W"}}}}},
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.0004; return real_clock end,
    IsPaused = function() return is_paused end,
    OnNetworkDisconnect = function() end,
    GetIndicatorLocationAndAngle = function(_, tx, tz, w, h)
        indicator_calls[#indicator_calls + 1] = {tx = tx, tz = tz, w = w, h = h}
        return 1200, 360, 45
    end,
    TheFrontEnd = {
        textProcessorWidget = nil,
        GetActiveScreen = function() return current_screen end,
        GetOpenScreenOfType = function(_, name)
            if current_screen and current_screen.name == name then return current_screen end
            return nil
        end,
        PushScreen = function(_, s) pushed_screens[#pushed_screens + 1] = s; current_screen = s end,
        PopScreen = function(_, s)
            if s and s.OnDestroy then s:OnDestroy() end
            if current_screen == s then current_screen = G.ThePlayer and G.ThePlayer.HUD or nil end
        end,
        overlayroot = make_widget("OverlayRoot"),
    },
    require = function(path)
        if path == "screens/redux/scrapbookdata" then return assert(load(DST_SCRAPBOOK_SOURCE))() end
        if path == "widgets/widget" then return function(name) return make_widget("Widget", name) end end
        if path == "widgets/image" then return function(atlas, tex) local w = make_widget("Image", tex); w.atlas = atlas; return w end end
        if path == "widgets/text" then return function(_, _, txt) local w = make_widget("Text"); w.text = txt or ""; return w end end
        if path == "widgets/imagebutton" then return function() local w = make_widget("ImageButton"); w.image = make_widget("Image"); return w end end
        if path == "widgets/screen" then return function(name) return make_widget("Screen", name) end end
        error("Unexpected require: " .. tostring(path))
    end,
    TheNet = {
        IsDedicated = function() return false end,
        IsServerPaused = function() return false end,
        GetSessionIdentifier = function() return "workshop-world-1" end,
    },
    TheInput = {
        OnControl = noop,
        OnMouseButton = noop,
        OnRawKey = noop,
        AddKeyHandler = function(_, fn) key_handlers[#key_handlers + 1] = fn; return fn end,
        GetWorldEntityUnderMouse = function() return hovered_world_ent end,
        GetHUDEntityUnderMouse = function() return hovered_hud_widget and {widget = hovered_hud_widget} or nil end,
        IsControlPressed = function(_, ctrl)
            if ctrl == 60 or ctrl == 61 then return map_zoom_pressed end
            return false
        end,
        IsMouseDown = function(_, btn) return btn == 1001 and rmb_down end,
        GetScreenPosition = function() return cursor_pos end,
    },
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, name) self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            if period <= 0.002 then frame_tick = fn
            elseif period == 0.1 and not watchdog_tick then watchdog_tick = fn
            elseif period < 0.21 and period > 0.04 then
                if not combat_task then combat_task = fn else rl_task = fn end
            end
            return {Cancel = function()
                if combat_task == fn then combat_task = nil end
                if rl_task == fn then rl_task = nil end
            end}
        end,
        DoStaticTaskInTime = function(_, _, fn) fn() end,
    },
    TheSim = {
        FindEntities = function() return world_ents end,
        GetScreenSize = function() return 1280, 720 end,
        GetScreenPos = function(_, x, _, z)
            if math.abs(x) > 15 or math.abs(z) > 15 then return 2000, 2000 end
            return 640 + x * 20, 360 + z * 20
        end,
        SetPersistentString = function(_, name, val) persistent_store[name] = val end,
        GetPersistentString = function(_, name, cb)
            local v = persistent_store[name]
            cb(v ~= nil, v or "")
        end,
        QueryServer = function(_, url)
            error("FORBIDDEN: Standalone Workshop bundle called QueryServer(" .. tostring(url) .. ")!")
        end,
    },
    TheWorld = {
        state = {phase = "night", cycles = 5, time = 0.65, season = "autumn", isfullmoon = false},
        HasTag = function(_, tag) return tag == "cave" and is_cave end,
        Map = {
            IsPassableAtPoint = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end,
            IsVisualGroundAtPoint = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end,
            IsOceanAtPoint = function() return false end,
            GetTileAtPoint = function() return is_cave and 17 or 6 end,
            GetTileCenterPoint = function(_, x, _, z) return math.floor(x / 4) * 4 + 2, 0, math.floor(z / 4) * 4 + 2 end,
        },
        GroundCreep = {OnCreep = function() return false end},
        GroundTiles = {},
        minimap = {
            MiniMap = {
                WorldPosToMapPos = function(_, x, z, _) return x / 512.0, z / 512.0 end,
                IsVisible = function() return minimap_visible end,
                ToggleVisibility = function() minimap_visible = not minimap_visible end,
                GetTextureHandle = function() return minimap_handle end,
                GetZoom = function() return minimap_zoom end,
                Zoom = function(_, delta) minimap_zoom = minimap_zoom + delta end,
                ResetOffset = noop,
            },
        },
    },
    TheCamera = {
        GetRightVec = function() return {x = 1, z = 0} end,
        GetDownVec = function() return {x = 0, z = -1} end,
    },
    RoadManager = {IsOnRoad = function() return false end},
    GROUND_ROADWAYS = {},
    GROUND_NAMES = {},
    WORLD_TILES = {},
    TUNING = {},
    INVERTED_WORLD_TILES = {[6] = "GRASS", [17] = "MUD"},
    CanPrototypeRecipe = function() return true end,
    CanEntitySeeTarget = function() return true end,
    CanEntitySeePoint = function() return true end,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, UseItemFromInvTile = 7, DropItemFromInvTile = 8, MakeRecipeFromMenu = 9, StopControl = 11},
    ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}, EQUIP = {code = 13}, PICKUP = {code = 14}, TOSS = {code = 15}, ADDFUEL = {code = 16}, RUMMAGE = {code = 17}, EAT = {code = 18}},
    AllRecipes = {torch = {name = "torch", product = "torch", rpc_id = 101, ingredients = {}, level = {}}},
    SendRPCToServer = function(code, a1, a2) sent_rpcs[#sent_rpcs + 1] = {code = code, a1 = a1, a2 = a2} end,
    Ents = {[501] = hambat, [502] = hat, [503] = lantern, [701] = spider, [702] = minotaur, [703] = altar, [704] = chester},
}

-- Strict.lua trap on G: any undeclared global read/write in any module throws immediately!
setmetatable(G, {
    __index = function(_, k)
        if k == "DST_MCP_Control" or k == "DST_MCP_BossRouter" or k == "DST_MCP_UiMapOracle"
            or k == "DST_MCP_UiCombatHud" or k == "DST_MCP_NativeRlHost" or k == "DST_MCP_NativeRlLua"
            or k == "DST_MCP_NativeRlOverworldWeights" or k == "DST_MCP_NativeRlCavesWeights"
            or k == "DST_MCP_NativeRlAgWeights"
            or k == "DST_MCP_MapUNetClient" or k == "DST_MCP_MapUNet_surface" or k == "DST_MCP_MapUNet_caves"
            or k == "getfenv" or k == "os" or k == "IsMigrating" or k == "Settings" or k == "RESET_ACTION"
            or k == "CONTROL_ROTATE_LEFT" or k == "CONTROL_ROTATE_RIGHT" or k == "CONTROL_MAP"
            or k == "CONTROL_ACTION" or k == "CONTROL_CONTROLLER_ATTACK" or k == "CONTROL_CONTROLLER_ACTION"
            or k == "CONTROL_CONTROLLER_ALTACTION" or k == "CONTROL_INVENTORY_USEONSELF"
            or k == "CONTROL_INVENTORY_USEONSCENE" or k == "CONTROL_INVENTORY_DROP"
            or k == "BufferedAction" or k == "Vector3" or k == "ACTIONS" or k == "CanEntitySeePoint"
            or k == "VEGGIES" or k == "FOODTYPE" or k == "Profile" or k == "TheWorld" then
            return nil
        end
        error("strict.lua trap: undeclared global read G." .. tostring(k))
    end,
})

-- Mirror real Build 768999 PlayerHud._ctor: controls is NIL until SetMainCharacter!
local hud_obj = make_widget("PlayerHud", "HUD")
hud_obj.controls = nil
hud_obj.SetMainCharacter = function(self)
    self.controls = {
        topright_root = make_widget("TopRightRoot"),
        bottomright_root = make_widget("BottomRightRoot"),
        mapcontrols = {minimapBtn = make_widget("MinimapBtn")},
    }
end
hud_obj.HasInputFocus = function() return has_input_focus end
hud_obj.IsMapScreenOpen = function() return current_screen and current_screen.name == "MapScreen" end
current_screen = hud_obj

G.ThePlayer = {
    GUID = 1, prefab = "wilson",
    HUD = hud_obj,
    IsValid = function() return true end,
    GetDisplayName = function() return "Wilson" end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function(_, e) local ex, _, ez = e.Transform:GetWorldPosition(); return ex * ex + ez * ez end,
    CanSeePointOnMiniMap = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end,
    player_classified = {},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function(_, a) return a == "idle_loop" end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {IsInLight = function() return true end, GetLightValue = function() return 0.9 end},
    IsInLight = function() return true end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            locomotor = nil, IsControlPressed = function() return false end,
            ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
        playeractionpicker = {
            GetLeftClickActions = function() return {} end, GetRightClickActions = function() return {} end,
            SortActionList = function() return {} end, GetInventoryActions = function() return {} end,
            GetEquippedActions = function() return {} end, GetSceneActions = function() return {} end,
            GetPointActions = function() return {} end,
        },
        skilltreeupdater = {GetActivatedSkills = function() return {} end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 120 end, Max = function() return 150 end, GetPercent = function() return 0.8 end},
        sanity = {GetCurrent = function() return 150 end, Max = function() return 200 end, GetPercent = function() return 0.75 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, CanBuild = function() return false end, HasIngredients = function() return false end, IsBuildBuffered = function() return false end, CanLearn = function() return true end, GetTechTrees = function() return {} end},
        inventory = {
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return hambat end
                if slot == "head" then return hat end
                return nil
            end,
            GetEquips = function() return {hands = hambat, head = hat} end,
            GetItems = function() return {lantern} end,
            GetOverflowContainer = function() return nil end,
            GetActiveItem = function() return nil end,
            GetNumSlots = function() return 15 end,
            IsFull = function() return false end,
        },
    },
}

local mod_config = {
    mod_profile = "full",
    show_hud = true,
    map_overlay_default = true,
    map_compass_arrow = true,
    map_corner_minimap = false,
    map_heatmap_opacity = 0.45,
    combat_passive_guard_default = false,
    combat_boss_auto_switch = true,
    combat_allow_heal = true,
    combat_allow_craft = true,
    combat_allow_panflute = true,
    combat_world_ring = true,
    key_settings = 111,
    key_fight = 114,
    key_clear = 118,
    key_evade = 120,
    key_passive_guard = 107,
    key_map_overlay = 110,
}

local mod_sources = {
    ["scripts/dst_mcp/control.lua"] = WS_CONTROL,
    ["scripts/dst_mcp/catalog_data.lua"] = WS_CATALOG_DATA,
    ["scripts/dst_mcp/ruins_actions.lua"] = WS_RUINS_ACTIONS,
    ["scripts/dst_mcp/native_rl_host.lua"] = WS_NATIVE_RL_HOST,
    ["scripts/dst_mcp/native_rl_lua_runtime.lua"] = WS_NATIVE_RL_RT,
    ["scripts/dst_mcp/native_rl_overworld_weights.lua"] = WS_NATIVE_RL_OW_WT,
    ["scripts/dst_mcp/native_rl_caves_weights.lua"] = WS_NATIVE_RL_CV_WT,
    ["scripts/dst_mcp/native_rl_ag_weights.lua"] = WS_NATIVE_RL_AG_WT,
    ["scripts/dst_mcp/cooking.lua"] = WS_COOKING,
    ["scripts/dst_mcp/boss_router.lua"] = WS_BOSS_ROUTER,
    ["scripts/dst_mcp/ui_map_oracle.lua"] = WS_UI_MAP,
    ["scripts/dst_mcp/ui_combat_hud.lua"] = WS_UI_HUD,
    ["scripts/dst_mcp/map_unet_client.lua"] = WS_MAP_CLIENT,
    ["scripts/dst_mcp/map_unet_surface.lua"] = WS_MAP_SURF,
    ["scripts/dst_mcp/map_unet_caves.lua"] = WS_MAP_CAVES,
}

local env = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    AddClassPostConstruct = function(cls, fn) class_hooks[cls] = fn end,
    GetModConfigData = function(name) return mod_config[name] end,
}
env.modimport = function(path)
    local src = assert(mod_sources[path], "missing Workshop module: " .. tostring(path))
    local fn = assert(load(src, "@workshop/" .. path, "t", env))
    return fn()
end

assert(load(WS_MODMAIN, "@workshop/modmain.lua", "t", env))()
postinit()

-- Verify HUD + MapScreen class hooks registered cleanly
assert(class_hooks["screens/playerhud"] ~= nil, "Must hook screens/playerhud")
assert(class_hooks["screens/mapscreen"] ~= nil, "Must hook screens/mapscreen")
assert(#key_handlers == 1, "Must register exactly one unified TheInput:AddKeyHandler dispatcher")

class_hooks["screens/playerhud"](hud_obj)

-- Helper: find named descendant widget
local function find_widget(root, target_name)
    if root.name == target_name then return root end
    for _, ch in ipairs(root.children or {}) do
        local f = find_widget(ch, target_name)
        if f then return f end
    end
    return nil
end

-- P0-1: Before SetMainCharacter creates hud.controls, pill & cmm MUST NOT fall back off-screen onto hud_obj!
assert(find_widget(hud_obj, "ConstantMindHudPill") == nil, "P0-1: HUD pill must wait for SetMainCharacter(controls)")
assert(find_widget(hud_obj, "ConstantMindMiniMap") == nil, "P0-1: Corner minimap must wait for SetMainCharacter(controls)")
hud_obj:SetMainCharacter(G.ThePlayer)

local pill = find_widget(hud_obj.controls.topright_root, "ConstantMindHudPill")
assert(pill ~= nil, "P0-1: HUD pill must attach to topright_root on SetMainCharacter")
assert(pill.x == -290 and pill.y == -32, "P0-1: HUD pill default offset must clear vanilla clock sidepanel")
local state_txt = pill.children[2]
assert(state_txt.text == "OFF", "Initial pill state must be OFF (Passive Guard defaults OFF), got " .. tostring(state_txt.text))
-- P0-5: Verify ImageButton ForceImageSize + scale_on_focus = false on HUD buttons
local cfg_btn = pill.children[3]
assert(cfg_btn.scale_on_focus == false and cfg_btn.forced_size ~= nil, "P0-5: ImageButton must use ForceImageSize & scale_on_focus=false")
local cmm = find_widget(hud_obj.controls.bottomright_root, "ConstantMindMiniMap")
assert(cmm ~= nil and cmm.visible == false, "P0-1: Optional corner minimap must attach to bottomright_root and default to hidden")
assert(cmm.y == 225, "P0-1: Corner minimap default y must clear vanilla mapcontrols")

-- 1. Standalone Map Oracle local 1.0s survey + sliced inference during MapScreen autopause!
clock = clock + 1.5
watchdog_tick()
local map_scr = make_widget("MapScreen", "MapScreen")
map_scr.minimap = make_widget("MiniMapRoot")
map_scr.minimap.bg = map_scr.minimap:AddChild(make_widget("Image", "map.tex"))
map_scr.minimap.img = map_scr.minimap:AddChild(make_widget("Image", "minimap_img"))
map_scr.decorationrootstatic = map_scr.minimap:AddChild(make_widget("Widget", "decorationrootstatic"))
map_scr.minimap.GetZoom = function() return 2.0 end
map_scr.decorationdata = {dirty = true}
map_scr.OnUpdate = function(self, dt)
    map_update_saw_zoom = G.TheInput:IsControlPressed(G.CONTROL_MAP_ZOOM_IN)
end
current_screen = map_scr
is_paused = true -- simulate solo MapScreen autopause!
class_hooks["screens/mapscreen"](map_scr)

-- P0-2: Verify MapWidget Z-order is strictly [bg, img, ConstantMindMapOverlay, decorationrootstatic]!
assert(map_scr.minimap.children[1] == map_scr.minimap.bg, "P0-2: map bg must stay at index 1")
assert(map_scr.minimap.children[2] == map_scr.minimap.img, "P0-2: map img must stay at index 2")
assert(map_scr.minimap.children[3].name == "ConstantMindMapOverlay", "P0-2: overlay must sit at index 3 above img and below decorationroot")
assert(map_scr.minimap.children[4] == map_scr.decorationrootstatic, "P0-2: decorationrootstatic must stay on top at index 4")

for i = 1, 700 do
    frame_tick()
    if (i % 50) == 0 then map_scr:OnUpdate(0.03) end
end
map_scr:OnUpdate(0.03)

local heat_pool = find_widget(map_scr.minimap, "ConstantMindHeatPool")
assert(heat_pool ~= nil, "MapScreen heatmap pool must exist")
local visible_heat = 0
for _, cell in ipairs(heat_pool.children) do
    if cell.visible then visible_heat = visible_heat + 1 end
end
assert(visible_heat > 0, "MapScreen pooled heatmap must render fog probability cells after standalone slicing")

-- P1-2 & P2: Drawer scroll-wheel capture + 50ms debounce (same-frame OnControl + OnMouseButton must NOT double-step!)
local drawer = find_widget(map_scr, "ConstantMindMapDrawer")
assert(drawer ~= nil, "MapScreen Biome & POI Picker Drawer must exist")
drawer.focus = true
assert(drawer:OnControl(G.CONTROL_MAP_ZOOM_OUT, true) == true, "P1-2: Drawer must consume CONTROL_MAP_ZOOM_OUT")
assert(drawer:OnMouseButton(G.MOUSEBUTTON_SCROLLDOWN, true) == true, "P1-2: Drawer must consume MOUSEBUTTON_SCROLLDOWN")
real_clock = real_clock + 0.1
assert(drawer:OnControl(G.CONTROL_MAP_ZOOM_IN, true) == true, "P1-2: Drawer must consume CONTROL_MAP_ZOOM_IN")
real_clock = real_clock + 0.1
assert(drawer:OnMouseButton(G.MOUSEBUTTON_SCROLLUP, true) == true, "P1-2: Drawer must consume MOUSEBUTTON_SCROLLUP")
map_zoom_pressed = true
map_scr:OnUpdate(0.03)
assert(map_update_saw_zoom == false, "P1-2: MapScreen:OnUpdate must suppress CONTROL_MAP_ZOOM_IN while drawer.focus is true")
drawer.focus = false
map_scr:OnUpdate(0.03)
assert(map_update_saw_zoom == true, "P1-2: MapScreen:OnUpdate must restore map zoom when drawer.focus is false")
map_zoom_pressed = false

-- Test N hotkey toggles MapScreen overlay (and ignores when textProcessorWidget is active)
local overlay = find_widget(map_scr.minimap, "ConstantMindMapOverlay")
assert(overlay.visible == true)
G.TheFrontEnd.textProcessorWidget = {}
key_handlers[1](110, true)
assert(overlay.visible == true, "N must be ignored when textProcessorWidget is active")
G.TheFrontEnd.textProcessorWidget = nil
key_handlers[1](110, true)
assert(overlay.visible == false, "N must hide MapScreen overlay")
key_handlers[1](110, true)
assert(overlay.visible == true, "N must restore MapScreen overlay")

map_scr:OnDestroy()
current_screen = hud_obj
is_paused = false

-- 2. Screen-edge compass arrow appears for unfound target (P0-3 half-extents args = 92, 44!)
watchdog_tick()
local compass = find_widget(hud_obj, "ConstantMindCompass")
assert(compass ~= nil and compass.visible == true, "Compass arrow should display toward top guidance target")
assert(#indicator_calls >= 1 and indicator_calls[#indicator_calls].w == 92 and indicator_calls[#indicator_calls].h == 44,
    "P0-3/#446: GetIndicatorLocationAndAngle must receive widget half-extents (92, 44), not full screen size")
-- Witness ancient_altar -> updates survey cleanly
world_ents = {spider, altar}
clock = clock + 1.5
watchdog_tick()

-- P1-5: Hovering a companion (Chester) must NOT target Chester in find_general_target!
world_ents = {chester}
hovered_world_ent = chester
key_handlers[1](114, true) -- R (falls back to clear_hostiles with empty target_ids, never locking Chester)
watchdog_tick()
G.TheInput:OnControl(G.CONTROL_MOVE_UP, true) -- stop immediately
world_ents = {spider}

-- 3. Safe input guard: typing in crafting search box (HasInputFocus=true) must NOT trigger Fight!
has_input_focus = true
hovered_world_ent = spider
key_handlers[1](114, true) -- R
assert(combat_task == nil, "R must NOT trigger combat while hud:HasInputFocus() is true")
has_input_focus = false

-- 4. Press R hovering spider -> General Combat (FIGHT crimson) + over_mod_ui whitelist + WASD panic-stop!
key_handlers[1](114, true)
assert(combat_task ~= nil, "R must start pure-Lua General Combat")
watchdog_tick()
assert(state_txt.text == "FIGHT", "Expected FIGHT pill badge, got " .. tostring(state_txt.text))
combat_task()
assert(#sent_rpcs >= 1, "General Combat pure-Lua tick must emit native RPCs")

-- Clicking mod HUD pill must NOT trigger manual takeover!
hovered_hud_widget = pill
G.TheInput:OnMouseButton(G.MOUSEBUTTON_LEFT, true)
assert(combat_task ~= nil, "Clicking mod HUD pill must NOT revoke active combat")
hovered_hud_widget = nil

-- Pressing WASD (outside mod UI) MUST revoke combat immediately and return pill to OFF!
G.TheInput:OnControl(G.CONTROL_MOVE_UP, true)
assert(combat_task == nil, "WASD must immediately revoke active combat")
assert(state_txt.text == "OFF", "Manual takeover must return pill to OFF")

-- 5. Unified Fight -> Boss Router lazy-loads Miniboss Specialist for minotaur and lazy-unloads on stop!
world_ents = {minotaur}
hovered_world_ent = minotaur
key_handlers[1](114, true) -- R
assert(combat_task ~= nil or rl_task ~= nil, "R on minotaur must start Boss Specialist")
watchdog_tick()
assert(state_txt.text == "MINIBOSS", "Expected MINIBOSS pill badge, got " .. tostring(state_txt.text))
if rl_task then rl_task() elseif combat_task then combat_task() end
-- Toggle R again -> stops Boss Specialist and lazy-unloads weights!
key_handlers[1](114, true)
watchdog_tick()
assert(state_txt.text == "OFF", "Toggling R must return MINIBOSS to OFF")
assert(G.package.loaded["dst_mcp/native_rl_ag_weights"] == nil, "Boss Router must clear package.loaded weights on disengage")

-- 6. Passive Guard (K) + Evade (X) pills!
key_handlers[1](107, true) -- K
watchdog_tick()
assert(state_txt.text == "PASSIVE GUARD", "K must toggle PASSIVE GUARD amber pill")
key_handlers[1](120, true) -- X
watchdog_tick()
assert(state_txt.text == "EVADE", "X must activate EVADE teal pill")
G.TheInput:OnControl(G.CONTROL_MOVE_LEFT, true)
assert(state_txt.text == "OFF", "Manual move must return EVADE+PASSIVE GUARD to OFF")

-- 7. Quick Settings & Click-to-Rebind Modal (O) + P0-4 BOTH unordered pairs() dispatch orders + persistent prefs!
real_clock = real_clock + 1.0
key_handlers[1](111, true) -- O opens modal
local modal = pushed_screens[#pushed_screens]
assert(modal ~= nil and modal.name == "ConstantMindSettingsModal", "O must open Quick Settings modal")
-- Order A: handle_key ran first -> FrontEnd delivers same-frame O to modal:OnRawKey -> MUST STAY OPEN!
modal:OnRawKey(111, true)
assert(current_screen == modal, "P0-4: Same-frame O dispatch to modal:OnRawKey must NOT immediately close modal")
-- Order B: after debounce (>50ms), modal:OnRawKey(O) closes modal -> handle_key same-frame O MUST STAY CLOSED!
real_clock = real_clock + 0.2
modal:OnRawKey(111, true)
assert(current_screen == hud_obj, "P0-4: Pressing O after debounce must close modal")
key_handlers[1](111, true)
assert(current_screen == hud_obj, "P0-4: Same-frame O dispatch to handle_key after close must NOT immediately reopen modal")

-- Reopen cleanly after debounce and test rebind + corner minimap toggle!
real_clock = real_clock + 0.2
key_handlers[1](111, true)
modal = pushed_screens[#pushed_screens]
assert(current_screen == modal, "O after debounce must reopen modal cleanly")
modal._cm_start_rebind("key_fight")
modal:OnRawKey(119, true) -- KEY_W (reserved!)
assert(modal._cm_get_status():find("reserved", 1, true) ~= nil, "Modal must reject reserved KEY_W")
modal:OnRawKey(106, true) -- KEY_J
assert(persistent_store["constant_mind_prefs"] ~= nil, "Rebind must persist JSON to constant_mind_prefs")
assert(persistent_store["constant_mind_prefs"]:find("106", 1, true) ~= nil, "Persisted prefs must record key_fight=106")
modal:OnRawKey(27, true) -- ESC closes modal
assert(current_screen == hud_obj, "ESC must close Quick Settings modal")

-- P1-3: HUD pill right-click drag consumes CONTROL_SECONDARY, scales by GetWorldScale, and releases on IsMouseDown=false!
pill.focus = true
assert(pill:OnControl(G.CONTROL_SECONDARY, true) == true, "P1-3: HUD pill must consume CONTROL_SECONDARY on focus")
pill.focus = false
rmb_down = true
cursor_pos = {x = 100, y = 100}
pill:OnMouseButton(G.MOUSEBUTTON_RIGHT, true, 100, 100)
cursor_pos = {x = 120, y = 90} -- delta (+20, -10) / world_scale 0.5 => (+40, -20)
watchdog_tick()
assert(pill.x == -250 and pill.y == -52, "P1-3: HUD drag must divide delta by GetWorldScale(), got (" .. tostring(pill.x) .. "," .. tostring(pill.y) .. ")")
rmb_down = false -- release outside pill focus!
watchdog_tick()
assert(persistent_store["constant_mind_prefs"]:find("-250", 1, true) ~= nil, "P1-3: Releasing RMB outside pill focus must end drag & persist position")

-- New binding J triggers Fight now!
world_ents = {spider}
hovered_world_ent = spider
key_handlers[1](106, true) -- J
assert(combat_task ~= nil, "Rebound key J must trigger Fight immediately")

-- P1-1 & P1-6: Enable Corner Minimap via modal toggle -> verifies SetSize(184,184) after SetTextureHandle AND non-nil tz frontier dot!
real_clock = real_clock + 0.2
key_handlers[1](111, true)
modal = pushed_screens[#pushed_screens]
local modal_root = modal.children[2]
local cmm_toggle, boss_footer_found = nil, false
for _, ch in ipairs(modal_root.children) do
    if type(ch.text) == "string" and ch.text:find("Corner HUD Minimap", 1, true) then
        cmm_toggle = ch
    end
    if type(ch.text) == "string" and ch.text == "Boss Specialists Available: 1 (more coming soon)" then
        boss_footer_found = true
    end
end
assert(boss_footer_found == true, "#446: Settings modal must show 'Boss Specialists Available: 1 (more coming soon)'")
assert(cmm_toggle ~= nil, "Must find Corner HUD Minimap toggle in Quick Settings modal")
local before_txt = cmm_toggle.text
cmm_toggle._on_click()
local after_txt = cmm_toggle.text
modal:OnRawKey(27, true)
watchdog_tick()
assert(cmm.visible == true, "Corner minimap must show when enabled (before=" .. tostring(before_txt) .. ", after=" .. tostring(after_txt) .. ", prefs=" .. tostring(persistent_store["constant_mind_prefs"]) .. ", cur_scr=" .. tostring(current_screen and current_screen.name) .. ")")
assert(cmm.children[2].w == 184 and cmm.children[2].h == 184, "P1-6: Corner minimap image must re-apply 184x184 after SetTextureHandle")
assert(cmm.children[3].visible == true, "P1-1: Corner minimap frontier dot must be visible (tz non-nil)")

-- 8. Corner Minimap auto-yields to Minimap HUD (controls.minimap_small)!
hud_obj.controls.minimap_small = make_widget("OtherMinimap")
watchdog_tick()
assert(cmm.visible == false, "Corner minimap must yield when controls.minimap_small exists")

-- 9. Disconnect cleanly disarms everything & unloads MapUNet!
G.OnNetworkDisconnect("E_CONNECTION_LOST", true, false)
assert(combat_task == nil and rl_task == nil, "OnNetworkDisconnect must stop active combat tasks")

-- P1-4 & P1-5: Direct boss_router unit assertions (nil caller_env unload + companion/ally exclusion)
do
    local br_mod = assert(load(WS_BOSS_ROUTER, "@br-unit", "t", env))()
    local test_env_g = {
        rawget = rawget, rawset = rawset, pairs = pairs, ipairs = ipairs, type = type,
        tostring = tostring, pcall = pcall, math = math, table = table,
        package = {loaded = {["dst_mcp/native_rl_ag_weights"] = true}},
        collectgarbage = collectgarbage,
        DST_MCP_NativeRlAgWeights = {dummy = true},
    }
    local br = br_mod.new(test_env_g, {env = nil, should_lazy_unload = function() return true end})
    assert(br.find_general_target(G.ThePlayer, chester) == nil, "P1-5: boss_router must reject companion Chester")
    assert(br.find_general_target(G.ThePlayer, spider) == spider, "P1-5: boss_router must accept hostile spider")
    br.unload_engine("unit_test", true)
    assert(test_env_g.DST_MCP_NativeRlAgWeights == nil, "P1-4: unload_engine with nil caller_env must still clear G global")
    assert(test_env_g.package.loaded["dst_mcp/native_rl_ag_weights"] == nil, "P1-4: unload_engine must clear package.loaded")
end

-- #449 + #446: Direct ui_map_oracle unit assertions for best_guidance_point, frontier arrival auto-infer,
-- Gift-icon clearance, >=16u chevron spacing, 0.28 chevron scale, revealed-cell skipping, and <=0.45 heatmap alpha!
do
    local mo_mod = assert(load(WS_UI_MAP, "@mo-unit", "t", env))()
    local u_now = 100.0
    local u_rev = 30
    local u_accepts = {}
    local u_prefs = {map_overlay_default = true, map_compass_arrow = true, map_heatmap_opacity = 0.75}
    local u_revealed_fn = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end
    local u_player = {
        IsValid = function() return true end,
        Transform = {GetWorldPosition = function() return 0, 0, 0 end},
        CanSeePointOnMiniMap = u_revealed_fn,
    }
    local u_ind_ret = {x = 80, y = 680, ang = 0}
    local u_ind_calls = {}
    local u_G = {
        rawget = rawget, rawset = rawset, pairs = pairs, ipairs = ipairs, type = type,
        tostring = tostring, tonumber = tonumber, pcall = pcall, math = math, table = table, string = string,
        require = G.require, UIFONT = "UIFONT",
        ANCHOR_MIDDLE = 0, ANCHOR_LEFT = 1, ANCHOR_TOP = 1, SCALEMODE_PROPORTIONAL = 2,
        ThePlayer = u_player,
        TheSim = {
            GetScreenSize = function() return 1280, 720 end,
            GetScreenPos = function() return 2000, 2000 end,
        },
        TheWorld = {
            minimap = {MiniMap = {WorldPosToMapPos = function(_, x, z, _) return x / 512.0, z / 512.0 end}},
        },
        GetIndicatorLocationAndAngle = function(_, tx, tz, w, h)
            u_ind_calls[#u_ind_calls + 1] = {tx = tx, tz = tz, w = w, h = h}
            return u_ind_ret.x, u_ind_ret.y, u_ind_ret.ang
        end,
    }
    -- Build tiny fake net with one revealed cell (>=0.25) and one unrevealed fog cell (<0.25)
    local buf_in, buf_poi = {}, {}
    for idx = 1, 64 * 64 * 40 do buf_in[idx] = 0.0 end
    for idx = 1, 64 * 64 * 2 do buf_poi[idx] = -10.0 end
    -- Cell (32, 32) near origin (revealed >= 0.25 -> must be skipped!)
    buf_in[(32 * 64 + 32) * 40 + 1] = 0.50
    buf_poi[(32 * 64 + 32) * 2 + 1] = 4.0
    -- Cell (40, 32) far east in fog (unrevealed 0.0 -> must render with alpha <= 0.45!)
    buf_in[(32 * 64 + 40) * 40 + 1] = 0.0
    buf_poi[(32 * 64 + 40) * 2 + 1] = 4.0
    local fake_net = {
        shard = "surface",
        config = {grid_size = 64, cont_channels = 32, tile_embed_dim = 8, num_pois = 2, num_biomes = 0},
        pois = {"poi_gold_rock", "poi_beefalo"},
        buf_in = buf_in,
        buf_poi = buf_poi,
    }
    local mo = mo_mod.new(u_G, {
        now = function() return u_now end,
        get_shard = function() return "surface" end,
        pref_get = function(k) return u_prefs[k] end,
        pref_set = function(k, v) u_prefs[k] = v end,
        map_unet_status = function() return {revealed_tiles = u_rev, running = false} end,
        map_unet_accept = function(req) u_accepts[#u_accepts + 1] = req end,
        get_active_net = function() return fake_net end,
    })
    mo.set_selected_target("poi_gold_rock")

    -- Case 1: Near frontier (d_fr = 10 <= 28u) -> advances directly to target_peak_world (120, 0)!
    mo.on_prediction_result({
        shard = "surface",
        predictions = {
            poi_gold_rock = {
                max_fog_prob = 0.72,
                peaks = {{x = 120, z = 0, probability = 0.72}},
                ranked_frontiers = {{x = 10, z = 0, target_peak_prob = 0.72, target_peak_world = {x = 120, z = 0}}},
            },
        },
    })
    local gx, gz, _, gkind = mo.best_guidance_point("surface", "poi_gold_rock", 0, 0, u_player)
    assert(gx == 120 and gz == 0 and gkind == "peak",
        "#449 Case 1: near frontier (<=28u) must advance to peak (120,0), got " .. tostring(gx) .. "," .. tostring(gz) .. " " .. tostring(gkind))

    -- Case 2: Far frontier (40, 10) aligned within 35 deg of peak (140, 0) -> advances directly to peak!
    mo.on_prediction_result({
        shard = "surface",
        predictions = {
            poi_gold_rock = {
                max_fog_prob = 0.72,
                peaks = {{x = 140, z = 0, probability = 0.72}},
                ranked_frontiers = {{x = 40, z = 10, target_peak_prob = 0.72, target_peak_world = {x = 140, z = 0}}},
            },
        },
    })
    gx, gz, _, gkind = mo.best_guidance_point("surface", "poi_gold_rock", 0, 0, u_player)
    assert(gx == 140 and gz == 0 and gkind == "peak",
        "#449 Case 2: aligned far frontier (<=35 deg) must guide directly to peak (140,0)")

    -- Case 3: Far frontier (0, 45) angled 90 deg (>35 deg detour) from peak (120, 0) -> routes via frontier!
    mo.on_prediction_result({
        shard = "surface",
        predictions = {
            poi_gold_rock = {
                max_fog_prob = 0.72,
                peaks = {{x = 120, z = 0, probability = 0.72}},
                ranked_frontiers = {{x = 0, z = 45, target_peak_prob = 0.72, target_peak_world = {x = 120, z = 0}}},
            },
        },
    })
    gx, gz, _, gkind = mo.best_guidance_point("surface", "poi_gold_rock", 0, 0, u_player)
    assert(gx == 0 and gz == 45 and gkind == "frontier",
        "#449 Case 3: far >35 deg detour must route via intermediate frontier (0,45)")

    -- Case 4: Close revealed peak (10, 0) -> skips to next unrevealed peak (160, -40)!
    mo.on_prediction_result({
        shard = "surface",
        predictions = {
            poi_gold_rock = {
                max_fog_prob = 0.80,
                peaks = {{x = 10, z = 0, probability = 0.80}, {x = 160, z = -40, probability = 0.61}},
                ranked_frontiers = {{x = 12, z = 0, target_peak_prob = 0.80, target_peak_world = {x = 10, z = 0}}},
            },
        },
    })
    gx, gz, _, gkind = mo.best_guidance_point("surface", "poi_gold_rock", 0, 0, u_player)
    assert(gx == 160 and gz == -40 and gkind == "peak",
        "#449 Case 4: revealed close peak must advance to next unrevealed peak (160,-40)")

    -- Case 5: Reaching within 20u of ranked_frontiers[1] auto-triggers forced inference even with <8 new tiles!
    local prev_accepts = #u_accepts
    u_now = u_now + 3.0
    u_rev = u_rev + 2 -- fewer than 8 new tiles, but player is 12u from frontier (12, 0)!
    mo.ingest_local_survey("w1", "surface", nil, {}, {}, {}, {}, {}, u_player, {}, {})
    assert(#u_accepts == prev_accepts + 1, "#449 Case 5: approaching within 20u of frontier must auto-trigger inference")

    -- Case 6: Compass Gift-icon clearance & (92, 44) extents!
    local u_hud = make_widget("PlayerHud", "UHUD")
    u_hud.IsMapScreenOpen = function() return false end
    mo.attach_hud(u_hud)
    mo.update_hud(u_hud)
    local u_comp = find_widget(u_hud, "ConstantMindCompass")
    assert(#u_ind_calls == 1 and u_ind_calls[1].w == 92 and u_ind_calls[1].h == 44, "#446: Compass must pass (92,44)")
    assert(u_comp.x >= 215, "#446: Compass in top-left gift zone must nudge x >= 215, got " .. tostring(u_comp.x))

    -- Case 7: MapScreen >=16u frontier chevron spacing, 0.28 chevron scale, revealed cell skipped, alpha <= 0.45!
    mo.on_prediction_result({
        shard = "surface",
        predictions = {
            poi_gold_rock = {
                max_fog_prob = 0.80,
                peaks = {{x = 160, z = 0, probability = 0.80}},
                ranked_frontiers = {
                    {x = 40, z = 0, target_peak_prob = 0.80, target_peak_world = {x = 160, z = 0}},
                    {x = 46, z = 0, target_peak_prob = 0.78, target_peak_world = {x = 160, z = 0}}, -- only 6u away -> SKIP!
                    {x = 70, z = 0, target_peak_prob = 0.75, target_peak_world = {x = 160, z = 0}}, -- 30u away -> SHOW!
                },
            },
        },
    })
    local u_map = make_widget("MapScreen", "UMap")
    u_map.minimap = make_widget("UMM")
    mo.attach_mapscreen(u_map)
    local u_fr_pool = find_widget(u_map.minimap, "ConstantMindFrontierPool")
    local u_fr_vis = 0
    for _, fw in ipairs(u_fr_pool.children) do
        assert(math.abs((fw.children[1].sx or 0) - 0.28) < 1e-6, "#446: Frontier chevron scale must be 0.28")
        if fw.visible then u_fr_vis = u_fr_vis + 1 end
    end
    assert(u_fr_vis == 2, "#446: Frontier chevrons within 16u must be deduplicated (expected 2 visible, got " .. tostring(u_fr_vis) .. ")")
    local u_hp = find_widget(u_map.minimap, "ConstantMindHeatPool")
    local u_heat_vis = 0
    for _, cell in ipairs(u_hp.children) do
        if cell.visible then
            u_heat_vis = u_heat_vis + 1
            assert((cell.tint[4] or 0) <= 0.4501, "#446: Heatmap alpha must be capped <= 0.45, got " .. tostring(cell.tint[4]))
        end
    end
    assert(u_heat_vis == 1, "#446: Only unrevealed fog cell (<0.25 revealed) should render (got " .. tostring(u_heat_vis) .. ")")

    -- Case 8: Multi-spawn poi_gold_rock keeps guidance + heatmap live with [Seen] after sighting rock2,
    -- while unique=true poi_pigking auto-clears guidance + heatmap with [Found] after sighting pigking!
    local fake_net2 = {
        shard = "surface",
        config = {grid_size = 64, cont_channels = 32, tile_embed_dim = 8, num_pois = 2, num_biomes = 0},
        pois = {"poi_gold_rock", "poi_pigking"},
        buf_in = buf_in,
        buf_poi = buf_poi,
    }
    -- Give poi_pigking (ch 2) the same fog cell so we can test auto-clear on unique witness
    buf_poi[(32 * 64 + 40) * 2 + 2] = 4.0
    fake_net.pois = fake_net2.pois
    mo.on_prediction_result({
        shard = "surface",
        predictions = {
            poi_gold_rock = {
                max_fog_prob = 0.80,
                peaks = {{x = 160, z = 0, probability = 0.80}},
                ranked_frontiers = {{x = 40, z = 0, target_peak_prob = 0.80, target_peak_world = {x = 160, z = 0}}},
            },
            poi_pigking = {
                max_fog_prob = 0.77,
                peaks = {{x = -140, z = 20, probability = 0.77}},
                ranked_frontiers = {{x = -36, z = 5, target_peak_prob = 0.77, target_peak_world = {x = -140, z = 20}}},
            },
        },
    })
    mo.ingest_local_survey("w1", "surface", nil, {}, {},
        {{prefab = "rock2", x = 15, z = 0}}, {}, {}, u_player,
        {{prefab = "beefalo", x = 10, z = 0, dead = true}}, {})
    -- Multi-spawn Gold Boulders MUST stay active after sighting one rock2!
    local g2x, g2z, _, g2k = mo.best_guidance_point("surface", "poi_gold_rock", 0, 0, u_player)
    assert(g2x == 160 and g2z == 0 and g2k == "peak",
        "#454: Multi-spawn poi_gold_rock must KEEP guiding to fog peak after sighting one rock2!")
    assert(mo.get_state().witnessed ~= nil and mo.get_state().completed == false,
        "#454: Multi-spawn poi_gold_rock should be witnessed ([Seen]) but NOT completed")
    u_map:OnUpdate(0.03)
    local u_drawer = find_widget(u_map, "ConstantMindMapDrawer")
    local saw_seen_tag = false
    for _, ch in ipairs(u_drawer.children) do
        for _, sub in ipairs(ch.children or {}) do
            if sub.text == "Gold Boulders [Seen]" then saw_seen_tag = true end
        end
    end
    assert(saw_seen_tag == true, "#454: MapScreen drawer must label witnessed multi-spawn POI as 'Gold Boulders [Seen]'")
    local u_heat_after_rock2 = 0
    for _, cell in ipairs(u_hp.children) do if cell.visible then u_heat_after_rock2 = u_heat_after_rock2 + 1 end end
    assert(u_heat_after_rock2 == 1, "#454: Fog heatmap must stay visible for multi-spawn poi_gold_rock after sighting rock2")

    -- Unique 1-per-world Pig King MUST auto-clear compass + heatmap and show [Found]!
    mo.set_selected_target("poi_pigking")
    local pkx0, pkz0 = mo.best_guidance_point("surface", "poi_pigking", 0, 0, u_player)
    assert(pkx0 == -140 and pkz0 == 20, "#454: Unseen poi_pigking must guide toward peak (-140, 20)")
    mo.ingest_local_survey("w1", "surface", nil, {}, {},
        {{prefab = "pigking", x = 20, z = 0}}, {}, {}, u_player, {}, {})
    assert(mo.best_guidance_point("surface", "poi_pigking", 0, 0, u_player) == nil,
        "#454: Unique poi_pigking MUST auto-clear guidance after sighting pigking!")
    assert(mo.get_state().completed == true, "#454: Unique poi_pigking must report completed == true")
    u_map:OnUpdate(0.03)
    local saw_found_tag = false
    for _, ch in ipairs(u_drawer.children) do
        for _, sub in ipairs(ch.children or {}) do
            if sub.text == "Pig King [Found]" then saw_found_tag = true end
        end
    end
    assert(saw_found_tag == true, "#454: MapScreen drawer must label witnessed unique landmark as 'Pig King [Found]'")
    local u_heat_after_pk = 0
    for _, cell in ipairs(u_hp.children) do if cell.visible then u_heat_after_pk = u_heat_after_pk + 1 end end
    assert(u_heat_after_pk == 0, "#454: Fog heatmap must auto-hide for unique poi_pigking after sighting pigking")

    mo.set_selected_target("biome_forest_all")
    mo.ingest_local_survey("w1", "surface", {terrain_type = "FOREST", x = 0, z = 0}, {}, {}, {}, {}, {}, u_player, {}, {})
    mo.on_prediction_result({shard="surface", full_id="hd1", predictions={biome_forest_all={
        peaks={{x=200,z=0,probability=0.44},{x=-220,z=0,probability=0.35}},
        heat={{200,0,0.44},{-220,0,0.35}}, max_fog_prob=0.44}}})
    assert(mo.get_state().backend == "full" and #mo.get_state().peaks == 2 and not mo.get_state().completed)
    -- Pure MapUNet v3 channels (poi_livingtree, poi_mandrake, poi_junkyard, poi_terrarium, ocean POIs)
    assert(mo.set_selected_target("poi_livingtree"))
    assert(not mo.get_state().witnessed)
    mo.on_prediction_result({shard="surface", full_id="hd2", predictions={poi_livingtree={
        peaks={{x=180,z=40,probability=0.61}},
        heat={{180,40,0.61}}, max_fog_prob=0.61}}})
    assert(mo.get_state().backend == "full" and mo.best_guidance_point("surface","poi_livingtree",0,0,u_player) == 180)
    mo.ingest_local_survey("w1", "surface", nil, {}, {}, {}, {{prefab="livingtree",x=13,z=4}}, {}, u_player, {}, {})
    assert(mo.get_state().witnessed ~= nil and not mo.get_state().completed)
    for _, v3_ch in ipairs({"poi_mandrake", "poi_junkyard", "poi_terrarium", "poi_crabking", "poi_pearl", "poi_moon_quay", "poi_mangroves", "biome_moonstone_forest", "biome_mandrake_forest", "biome_deep_forest", "biome_triple_mactusk", "biome_ocean_waterlogged"}) do
        assert(mo.set_selected_target(v3_ch), "v3 surface channel must be selectable: " .. v3_ch)
    end
    -- Dead beefalo must NOT falsely mark poi_beefalo witnessed!
    mo.set_selected_target("poi_beefalo")
    assert(mo.get_state().witnessed == nil, "#449 Case 8: Dead beefalo must NOT falsely mark poi_beefalo witnessed")
end

-- Verify unified dst_native_v1.2 pure-Lua runtime loads all 3 specialists (overworld, caves, ag) and steps legally.
do
    local rt_mod = assert(load(WS_NATIVE_RL_RT, "@native-rl-rt", "t", env))()
    local w_ow = assert(load(WS_NATIVE_RL_OW_WT, "@native-rl-ow", "t", env))()
    local w_cv = assert(load(WS_NATIVE_RL_CV_WT, "@native-rl-cv", "t", env))()
    local w_ag = assert(load(WS_NATIVE_RL_AG_WT, "@native-rl-ag", "t", env))()
    local eng = rt_mod.create_engine({overworld = w_ow, caves = w_cv, ag = w_ag}, G)
    for _, sp in ipairs({"overworld", "caves", "ag"}) do
        local res = eng.step_snapshot({
            shard = sp == "overworld" and "surface" or "caves",
            task = {mode = 0, designated_guids = {}},
            player = {x = 0, z = 0, vx = 0, vz = 0, rot_deg = 0, hp = 150, hp_max = 150, hunger = 150, hunger_max = 150, sanity = 200, sanity_max = 200, in_light = true, light_val = 1, vis_radius = 18},
            world = {phase = "day", season = "autumn", day = 1},
            rays = {clr8 = {1,1,1,1,1,1,1,1}, light8 = {1,1,1,1,1,1,1,1}, web8 = {1,1,1,1,1,1,1,1}},
            inventory = {},
            entities = {{guid = 9001, prefab = sp == "ag" and "minotaur" or "spider", x = 4, z = 0, vx = 0, vz = 0, rot_deg = 180, phys_radius = 0.5, is_hostile = true, has_combat = true, primary_action = "attack", can_attack = true}},
            recipes = {},
        }, sp)
        assert(res and res.ok == true, "native_rl_lua_runtime must step cleanly for specialist=" .. sp)
        assert(res.rl_policy and res.rl_policy.specialist == sp, "specialist tag mismatch: " .. tostring(res.rl_policy and res.rl_policy.specialist))
        assert(type(res.rl_policy.p_win) == "number", "Risk Advisor p_win must be numeric")
    end
end

TEST_WORKSHOP_SANDBOX_OK = true
`;

  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    for (const [name, value] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['WS_MODMAIN', readFileSync(join(outDir, 'modmain.lua'), 'utf8')],
      ['WS_CONTROL', readFileSync(join(outDir, 'scripts/dst_mcp/control.lua'), 'utf8')],
      ['WS_CATALOG_DATA', readFileSync(join(outDir, 'scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['WS_RUINS_ACTIONS', readFileSync(join(outDir, 'scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['WS_NATIVE_RL_HOST', readFileSync(join(outDir, 'scripts/dst_mcp/native_rl_host.lua'), 'utf8')],
      ['WS_NATIVE_RL_RT', readFileSync(join(outDir, 'scripts/dst_mcp/native_rl_lua_runtime.lua'), 'utf8')],
      ['WS_NATIVE_RL_OW_WT', readFileSync(join(outDir, 'scripts/dst_mcp/native_rl_overworld_weights.lua'), 'utf8')],
      ['WS_NATIVE_RL_CV_WT', readFileSync(join(outDir, 'scripts/dst_mcp/native_rl_caves_weights.lua'), 'utf8')],
      ['WS_NATIVE_RL_AG_WT', readFileSync(join(outDir, 'scripts/dst_mcp/native_rl_ag_weights.lua'), 'utf8')],
      ['WS_COOKING', readFileSync(join(outDir, 'scripts/dst_mcp/cooking.lua'), 'utf8')],
      ['WS_BOSS_ROUTER', readFileSync(join(outDir, 'scripts/dst_mcp/boss_router.lua'), 'utf8')],
      ['WS_UI_MAP', readFileSync(join(outDir, 'scripts/dst_mcp/ui_map_oracle.lua'), 'utf8')],
      ['WS_UI_HUD', readFileSync(join(outDir, 'scripts/dst_mcp/ui_combat_hud.lua'), 'utf8')],
      ['WS_MAP_CLIENT', readFileSync(join(outDir, 'scripts/dst_mcp/map_unet_client.lua'), 'utf8')],
      ['WS_MAP_SURF', readFileSync(join(outDir, 'scripts/dst_mcp/map_unet_surface.lua'), 'utf8')],
      ['WS_MAP_CAVES', readFileSync(join(outDir, 'scripts/dst_mcp/map_unet_caves.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(L, to_luastring(value));
      lua.lua_setglobal(L, to_luastring(name));
    }
    const status = lauxlib.luaL_dostring(L, to_luastring(harness));
    const errMsg = status === 0 ? null : to_jsstring(lua.lua_tostring(L, -1));
    assert.equal(status, 0, `Workshop standalone strict sandbox failed: ${errMsg}`);
    lua.lua_getglobal(L, to_luastring('TEST_WORKSHOP_SANDBOX_OK'));
    assert.equal(lua.lua_toboolean(L, -1), true);
  } finally {
    lua.lua_close(L);
  }
});
