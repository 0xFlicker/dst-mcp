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

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

test('build-workshop emits a zero-HTTP standalone bundle with transparency headers and strict audit gate', async t => {
  const outDir = await mkdtemp(join(tmpdir(), 'constant-mind-workshop-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));

  const res = await buildWorkshop({ rootDir: project, outDir });
  assert.ok(res.strippedBlocks >= 18, `Expected >=18 stripped MCP blocks, got ${res.strippedBlocks}`);
  assert.ok(res.files.includes('modmain.lua'));
  assert.ok(res.files.includes('modinfo.lua'));
  assert.ok(res.files.includes('preview.jpg'));
  assert.ok(res.files.includes('scripts/dst_mcp/boss_router.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/ui_map_oracle.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/ui_combat_hud.lua'));
  assert.ok(!res.files.includes('AGENTS.md'), 'Workshop bundle must exclude dev AGENTS.md');
  assert.ok(!res.files.includes('README.md'), 'Workshop bundle must exclude dev README.md');
  assert.ok(!res.files.includes('scripts/dst_mcp/combat.lua'), 'Retired combat.lua must never appear');

  const modmain = readFileSync(join(outDir, 'modmain.lua'), 'utf8');
  assert.match(modmain, /local MCP_BRIDGE_INCLUDED = false/);
  assert.equal(/QueryServer|127\.0\.0\.1|8766|8767|8768|8769/.test(modmain), false, 'Workshop modmain must contain zero HTTP/port references');

  for (const wfile of [
    'scripts/dst_mcp/combat_lua_weights.lua',
    'scripts/dst_mcp/ag_lua_weights.lua',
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
      assert(empty.version == "0.24.0")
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
  function w:SetText() end
  function w:SetFont() end
  function w:SetTextSize() end
  function w:SetTextColour() end
  function w:SetOnClick() end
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
  pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
  math = math, table = table, string = string, tostring = tostring, type = type,
  rawget = rawget, rawset = rawset, coroutine = coroutine, collectgarbage = collectgarbage,
  package = {loaded = {}}, load = load, loadstring = load, json = jsonenv,
  UIFONT = "talkingfont", ANCHOR_LEFT = 1, ANCHOR_BOTTOM = 2, SCALEMODE_PROPORTIONAL = 1,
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
    AddComponent = function(self, n) self.components[n] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
    DoStaticPeriodicTask = function(_, period, fn)
      if period == 0.25 then exchange_tick = fn elseif period == 0.1 then watchdog_tick = fn end
      return {Cancel = noop}
    end,
    DoStaticTaskInTime = function(_, _, fn) fn() end,
  },
  TheSim = {
    FindEntities = function() return {} end,
    GetScreenSize = function() return 1280, 720 end,
    GetPersistentString = function(_, _, cb) cb(false, "") end,
    SetPersistentString = noop,
    QueryServer = function(_, url, cb, _, body)
      assert(url == "http://127.0.0.1:8766/exchange", "Dev mode must still hit local MCP bridge")
      ex_body, ex_cb = body, cb
    end,
  },
  TheWorld = {
    state = {phase = "day", cycles = 0, time = 0.2, season = "autumn", isfullmoon = false},
    HasTag = function() return false end,
    Map = {IsPassableAtPoint = function() return true end, IsVisualGroundAtPoint = function() return true end, IsOceanAtPoint = function() return false end, GetTileAtPoint = function() return 6 end, GetTileCenterPoint = function() return 2, 0, 2 end},
    GroundCreep = {OnCreep = function() return false end},
    GroundTiles = {},
  },
  RoadManager = {IsOnRoad = function() return false end},
  GROUND_ROADWAYS = {}, GROUND_NAMES = {}, INVERTED_WORLD_TILES = {[6] = "GRASS"},
  CanPrototypeRecipe = function() return true end, CanEntitySeeTarget = function() return true end,
  EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
  RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, AttackButton = 5},
  ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}},
  AllRecipes = {}, SendRPCToServer = noop, Ents = {},
  ThePlayer = {
    GUID = 1, prefab = "wilson", HUD = hud,
    IsValid = function() return true end, GetDisplayName = function() return "Wilson" end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetPhysicsRadius = function() return 0.5 end,
    CanSeePointOnMiniMap = function() return true end,
    player_classified = {},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end},
    LightWatcher = {IsInLight = function() return true end, GetLightValue = function() return 1 end},
    IsInLight = function() return true end,
    components = {
      playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop, GetPlatformRelativePosition = function(_, x, z) return nil, x, z end},
      playeractionpicker = {GetLeftClickActions = function() return {} end, GetRightClickActions = function() return {} end, SortActionList = function() return {} end, GetInventoryActions = function() return {} end, GetEquippedActions = function() return {} end, GetSceneActions = function() return {} end, GetPointActions = function() return {} end},
      skilltreeupdater = {GetActivatedSkills = function() return {} end},
    },
    replica = {
      health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
      hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
      sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
      combat = {CanTarget = function() return true end},
      builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, CanBuild = function() return false end, HasIngredients = function() return false end, IsBuildBuffered = function() return false end, CanLearn = function() return true end, GetTechTrees = function() return {} end},
      inventory = {GetEquippedItem = function() return nil end, GetEquips = function() return {} end, GetItems = function() return {} end, GetOverflowContainer = function() return nil end, GetActiveItem = function() return nil end, GetNumSlots = function() return 15 end, IsFull = function() return false end},
    },
  },
}
local srcs = {
  ["scripts/dst_mcp/control.lua"] = DEV_CONTROL,
  ["scripts/dst_mcp/boss_router.lua"] = DEV_BOSS,
  ["scripts/dst_mcp/ui_map_oracle.lua"] = DEV_MAP,
  ["scripts/dst_mcp/ui_combat_hud.lua"] = DEV_HUD,
}
local env = {
  GLOBAL = G,
  AddGamePostInit = function(fn) postinit = fn end,
  AddClassPostConstruct = function(c, fn) class_hooks[c] = fn end,
  GetModConfigData = function() return nil end,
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
        tint = {1, 1, 1, 1},
        text = "",
        inst = {ImageWidget = {SetTextureHandle = function(self, h) self._handle = h end}},
    }
    function w:AddChild(child) child.parent = self; self.children[#self.children + 1] = child; return child end
    function w:Show() self.visible = true end
    function w:Hide() self.visible = false end
    function w:SetPosition(x, y, z) self.x, self.y, self.z = x or 0, y or 0, z or 0 end
    function w:GetPosition() return {x = self.x, y = self.y, z = self.z, Get = function() return self.x, self.y, self.z end} end
    function w:SetSize(ww, hh) self.w, self.h = ww, hh end
    function w:SetScale() end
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
    function w:MoveToBack() end
    function w:MoveToFront() end
    return w
end

local function make_mob(guid, prefab, x, z, targeting_player)
    return {
        GUID = guid, prefab = prefab,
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
    SCALEMODE_PROPORTIONAL = 1, SCALEMODE_FILLSCREEN = 0,
    BLENDMODE = {Additive = 1},
    FRAMES = 1 / 30,
    CONTROL_MOVE_UP = 1, CONTROL_MOVE_DOWN = 2, CONTROL_MOVE_LEFT = 3, CONTROL_MOVE_RIGHT = 4,
    CONTROL_PRIMARY = 5, CONTROL_SECONDARY = 6, CONTROL_ZOOM_IN = 9, CONTROL_ZOOM_OUT = 10,
    CONTROL_ATTACK = 30,
    MOUSEBUTTON_LEFT = 1000, MOUSEBUTTON_RIGHT = 1001,
    KEY_1 = 49, KEY_2 = 50, KEY_3 = 51, KEY_4 = 52, KEY_5 = 53, KEY_6 = 54, KEY_7 = 55, KEY_8 = 56, KEY_9 = 57, KEY_0 = 48,
    KEY_ESCAPE = 27, KEY_BACKSPACE = 8, KEY_DELETE = 127,
    STRINGS = {UI = {CONTROLSSCREEN = {INPUTS = {[1] = {[106] = "J", [114] = "R", [111] = "O", [119] = "W"}}}}},
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.0004; return real_clock end,
    IsPaused = function() return is_paused end,
    OnNetworkDisconnect = function() end,
    GetIndicatorLocationAndAngle = function(_, tx, tz, w, h) return w - 40, h * 0.5, 45 end,
    TheFrontEnd = {
        textProcessorWidget = nil,
        GetActiveScreen = function() return current_screen end,
        GetOpenScreenOfType = function(_, name)
            if current_screen and current_screen.name == name then return current_screen end
            return nil
        end,
        PushScreen = function(_, s) pushed_screens[#pushed_screens + 1] = s; current_screen = s end,
        PopScreen = function(_, s)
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
    },
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, name) self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            if period <= 0.002 then frame_tick = fn
            elseif period == 0.1 then watchdog_tick = fn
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
        GetScreenPos = function(_, x, _, z) return 640 + x * 20, 360 + z * 20 end,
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
    Ents = {[501] = hambat, [502] = hat, [503] = lantern, [701] = spider, [702] = minotaur, [703] = altar},
}

-- Strict.lua trap on G: any undeclared global read/write in any module throws immediately!
setmetatable(G, {
    __index = function(_, k)
        if k == "DST_MCP_Control" or k == "DST_MCP_BossRouter" or k == "DST_MCP_UiMapOracle"
            or k == "DST_MCP_UiCombatHud" or k == "DST_MCP_CombatLua" or k == "DST_MCP_CombatLuaWeights"
            or k == "DST_MCP_AgLua" or k == "DST_MCP_AgLuaWeights"
            or k == "DST_MCP_MapUNetClient" or k == "DST_MCP_MapUNet_surface" or k == "DST_MCP_MapUNet_caves"
            or k == "getfenv" or k == "os" or k == "IsMigrating" or k == "Settings" or k == "RESET_ACTION"
            or k == "CONTROL_ROTATE_LEFT" or k == "CONTROL_ROTATE_RIGHT" or k == "CONTROL_MAP"
            or k == "CONTROL_ACTION" or k == "CONTROL_CONTROLLER_ATTACK" or k == "CONTROL_CONTROLLER_ACTION"
            or k == "CONTROL_CONTROLLER_ALTACTION" or k == "CONTROL_INVENTORY_USEONSELF"
            or k == "CONTROL_INVENTORY_USEONSCENE" or k == "CONTROL_INVENTORY_DROP"
            or k == "BufferedAction" or k == "Vector3" or k == "ACTIONS" then
            return nil
        end
        error("strict.lua trap: undeclared global read G." .. tostring(k))
    end,
})

local hud_obj = make_widget("PlayerHud", "HUD")
hud_obj.controls = {
    topright_root = make_widget("TopRightRoot"),
    bottomright_root = make_widget("BottomRightRoot"),
    mapcontrols = {minimapBtn = make_widget("MinimapBtn")},
}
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
    ["scripts/dst_mcp/cooking.lua"] = WS_COOKING,
    ["scripts/dst_mcp/boss_router.lua"] = WS_BOSS_ROUTER,
    ["scripts/dst_mcp/ui_map_oracle.lua"] = WS_UI_MAP,
    ["scripts/dst_mcp/ui_combat_hud.lua"] = WS_UI_HUD,
    ["scripts/dst_mcp/combat_lua_runtime.lua"] = WS_COMBAT_RT,
    ["scripts/dst_mcp/combat_lua_weights.lua"] = WS_COMBAT_WT,
    ["scripts/dst_mcp/ag_lua_runtime.lua"] = WS_AG_RT,
    ["scripts/dst_mcp/ag_lua_weights.lua"] = WS_AG_WT,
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

local pill = find_widget(hud_obj.controls.topright_root, "ConstantMindHudPill")
assert(pill ~= nil, "HUD pill must attach to topright_root")
local state_txt = pill.children[2]
assert(state_txt.text == "OFF", "Initial pill state must be OFF (Passive Guard defaults OFF), got " .. tostring(state_txt.text))
local cmm = find_widget(hud_obj.controls.bottomright_root, "ConstantMindMiniMap")
assert(cmm ~= nil and cmm.visible == false, "Optional corner minimap must default to hidden")

-- 1. Standalone Map Oracle local 1.0s survey + sliced inference during MapScreen autopause!
clock = clock + 1.5
watchdog_tick()
local map_scr = make_widget("MapScreen", "MapScreen")
map_scr.minimap = make_widget("MiniMapRoot")
map_scr.minimap.GetZoom = function() return 2.0 end
map_scr.decorationdata = {dirty = true}
current_screen = map_scr
is_paused = true -- simulate solo MapScreen autopause!
class_hooks["screens/mapscreen"](map_scr)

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

-- Test drawer scroll-wheel zoom capture
local drawer = find_widget(map_scr, "ConstantMindMapDrawer")
assert(drawer ~= nil, "MapScreen Biome & POI Picker Drawer must exist")
drawer.focus = true
assert(drawer:OnControl(G.CONTROL_ZOOM_OUT, true) == true, "Drawer must consume CONTROL_ZOOM_OUT on hover")
assert(drawer:OnControl(G.CONTROL_ZOOM_IN, true) == true, "Drawer must consume CONTROL_ZOOM_IN on hover")
drawer.focus = false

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

-- 2. Screen-edge compass arrow appears for unfound target and auto-clears when witnessed!
watchdog_tick()
local compass = find_widget(hud_obj, "ConstantMindCompass")
assert(compass ~= nil and compass.visible == true, "Compass arrow should display toward top frontier")
-- Witness ancient_altar and select poi_ancient_altar -> compass auto-clears!
world_ents = {spider, altar}
clock = clock + 1.5
watchdog_tick()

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
assert(G.package.loaded["dst_mcp/ag_lua_weights"] == nil, "Boss Router must clear package.loaded weights on disengage")

-- 6. Passive Guard (K) + Evade (X) pills!
key_handlers[1](107, true) -- K
watchdog_tick()
assert(state_txt.text == "PASSIVE GUARD", "K must toggle PASSIVE GUARD amber pill")
key_handlers[1](120, true) -- X
watchdog_tick()
assert(state_txt.text == "EVADE", "X must activate EVADE teal pill")
G.TheInput:OnControl(G.CONTROL_MOVE_LEFT, true)
assert(state_txt.text == "OFF", "Manual move must return EVADE+PASSIVE GUARD to OFF")

-- 7. Quick Settings & Click-to-Rebind Modal (O) + persistent prefs + Reset to Defaults!
key_handlers[1](111, true) -- O
local modal = pushed_screens[#pushed_screens]
assert(modal ~= nil and modal.name == "ConstantMindSettingsModal", "O must open Quick Settings modal")
modal._cm_start_rebind("key_fight")
modal:OnRawKey(119, true) -- KEY_W (reserved!)
assert(modal._cm_get_status():find("reserved", 1, true) ~= nil, "Modal must reject reserved KEY_W")
modal:OnRawKey(106, true) -- KEY_J
assert(persistent_store["constant_mind_prefs"] ~= nil, "Rebind must persist JSON to constant_mind_prefs")
assert(persistent_store["constant_mind_prefs"]:find("106", 1, true) ~= nil, "Persisted prefs must record key_fight=106")
modal:OnRawKey(27, true) -- ESC closes modal
assert(current_screen == hud_obj, "ESC must close Quick Settings modal")

-- New binding J triggers Fight now!
world_ents = {spider}
hovered_world_ent = spider
key_handlers[1](106, true) -- J
assert(combat_task ~= nil, "Rebound key J must trigger Fight immediately")

-- 8. Corner Minimap auto-yields to Minimap HUD (controls.minimap_small)!
hud_obj.controls.minimap_small = make_widget("OtherMinimap")
watchdog_tick()
assert(cmm.visible == false, "Corner minimap must yield when controls.minimap_small exists")

-- 9. Disconnect cleanly disarms everything & unloads MapUNet!
G.OnNetworkDisconnect("E_CONNECTION_LOST", true, false)
assert(combat_task == nil and rl_task == nil, "OnNetworkDisconnect must stop active combat tasks")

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
      ['WS_COOKING', readFileSync(join(outDir, 'scripts/dst_mcp/cooking.lua'), 'utf8')],
      ['WS_BOSS_ROUTER', readFileSync(join(outDir, 'scripts/dst_mcp/boss_router.lua'), 'utf8')],
      ['WS_UI_MAP', readFileSync(join(outDir, 'scripts/dst_mcp/ui_map_oracle.lua'), 'utf8')],
      ['WS_UI_HUD', readFileSync(join(outDir, 'scripts/dst_mcp/ui_combat_hud.lua'), 'utf8')],
      ['WS_COMBAT_RT', readFileSync(join(outDir, 'scripts/dst_mcp/combat_lua_runtime.lua'), 'utf8')],
      ['WS_COMBAT_WT', readFileSync(join(outDir, 'scripts/dst_mcp/combat_lua_weights.lua'), 'utf8')],
      ['WS_AG_RT', readFileSync(join(outDir, 'scripts/dst_mcp/ag_lua_runtime.lua'), 'utf8')],
      ['WS_AG_WT', readFileSync(join(outDir, 'scripts/dst_mcp/ag_lua_weights.lua'), 'utf8')],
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
