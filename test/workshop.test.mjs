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
  assert.ok(res.files.includes('scripts/dst_mcp/ag_host.lua'));
  assert.ok(res.files.includes('scripts/dst_mcp/combat_host.lua'));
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
    'scripts/dst_mcp/combat_surface_weights.lua',
    'scripts/dst_mcp/combat_caves_weights.lua',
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
  ["scripts/dst_mcp/catalog_data.lua"] = DEV_CATALOG_DATA,
  ["scripts/dst_mcp/ruins_actions.lua"] = DEV_RUINS_ACTIONS,
  ["scripts/dst_mcp/ag_host.lua"] = DEV_AG_HOST,
  ["scripts/dst_mcp/combat_host.lua"] = DEV_COMBAT_HOST,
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
      ['DEV_CATALOG_DATA', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DEV_RUINS_ACTIONS', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DEV_AG_HOST', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['DEV_COMBAT_HOST', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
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
            or k == "DST_MCP_UiCombatHud" or k == "DST_MCP_CombatLua" or k == "DST_MCP_CombatLuaWeights"
            or k == "DST_MCP_CombatSurfaceWeights" or k == "DST_MCP_CombatCavesWeights"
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
    ["scripts/dst_mcp/ag_host.lua"] = WS_AG_HOST,
    ["scripts/dst_mcp/combat_host.lua"] = WS_COMBAT_HOST,
    ["scripts/dst_mcp/cooking.lua"] = WS_COOKING,
    ["scripts/dst_mcp/boss_router.lua"] = WS_BOSS_ROUTER,
    ["scripts/dst_mcp/ui_map_oracle.lua"] = WS_UI_MAP,
    ["scripts/dst_mcp/ui_combat_hud.lua"] = WS_UI_HUD,
    ["scripts/dst_mcp/combat_lua_runtime.lua"] = WS_COMBAT_RT,
    ["scripts/dst_mcp/combat_surface_weights.lua"] = WS_COMBAT_SURF_WT,
    ["scripts/dst_mcp/combat_caves_weights.lua"] = WS_COMBAT_CAVES_WT,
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
        package = {loaded = {["dst_mcp/ag_lua_weights"] = true}},
        collectgarbage = collectgarbage,
        DST_MCP_AgLuaWeights = {dummy = true},
    }
    local br = br_mod.new(test_env_g, {env = nil, should_lazy_unload = function() return true end})
    assert(br.find_general_target(G.ThePlayer, chester) == nil, "P1-5: boss_router must reject companion Chester")
    assert(br.find_general_target(G.ThePlayer, spider) == spider, "P1-5: boss_router must accept hostile spider")
    br.unload_engine("unit_test", true)
    assert(test_env_g.DST_MCP_AgLuaWeights == nil, "P1-4: unload_engine with nil caller_env must still clear G global")
    assert(test_env_g.package.loaded["dst_mcp/ag_lua_weights"] == nil, "P1-4: unload_engine must clear package.loaded")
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

-- #459: Live glowberry spam guard in combat_lua_runtime.lua (with live_glowberry_guard=true)
-- while preserving 1:1 sim verb_mask parity when live_glowberry_guard is omitted!
do
    local rt_mod = assert(load(WS_COMBAT_RT, "@combat-rt-glow", "t", env))()
    local enc_live = rt_mod.create_encoder(G, {live_glowberry_guard = true})
    local enc_sim = rt_mod.create_encoder(G)

    local function glow_frame(t, opts)
        return {
            sim_t = t, lc = "in_game",
            world = {shard = opts.shard or "caves", phase = opts.phase or "night", full_moon = false},
            goal = {mode = opts.mode or "clear_hostiles"},
            p = {
                x = 0, z = 0, hp = 150, hun = 150, san = 150,
                in_light = opts.in_light,
                glow_rem = opts.glow_rem,
                hands = opts.hands or "hambat", hands_pct = 1.0,
                inv = {glow_cnt = opts.glow_cnt or 20, free_slots = 5},
            },
            mobs = {}, hazards = {}, loot = {},
        }
    end

    -- (a) Caves + standing hands-free in ground-lantern light with hambat + 20 wormlight_lesser -> MASKED (0)!
    local r_lit = enc_live.extract_frame(glow_frame(1.0, {shard = "caves", in_light = true, hands = "hambat", glow_cnt = 20}))
    assert(r_lit.verb_mask[14] == 0, "#459(a): Standing in ground-lantern light with weapon must mask EAT_GLOWBERRY = 0")
    -- Sim-parity encoder (default opts=nil) still keeps exact sim verb_mask[14] = 1!
    local r_sim = enc_sim.extract_frame(glow_frame(1.0, {shard = "caves", in_light = true, hands = "hambat", glow_cnt = 20}))
    assert(r_sim.verb_mask[14] == 1, "#459(sim): Default encoder must preserve exact sim verb_mask[14] parity")

    -- (a2) Surface daytime -> MASKED (0) even if in_light=false!
    local r_day = enc_live.extract_frame(glow_frame(1.1, {shard = "surface", phase = "day", in_light = false, hands = "hambat", glow_cnt = 20}))
    assert(r_day.verb_mask[14] == 0, "#459(a2): Surface daytime must mask EAT_GLOWBERRY = 0")

    -- (b) Caves darkness with glow_rem=0 -> ALLOWED (1); after pending eat RPC -> MASKED (0) before inv decrements;
    -- after inv decrements 20->19 (glow_rem=60s) -> STILL MASKED (0) while glow_rem > 22s!
    local r_dark = enc_live.extract_frame(glow_frame(2.0, {shard = "caves", in_light = false, hands = "hambat", glow_cnt = 20}))
    assert(r_dark.verb_mask[14] == 1, "#459(b): Darkness with glow_rem=0 must permit 1 EAT_GLOWBERRY")
    enc_live.observe_rpcs({{rpc = "UseItemFromInvTile", action = "EAT", item = {prefab = "wormlight_lesser"}}}, 2.0, 0, 0, false)
    local r_pend = enc_live.extract_frame(glow_frame(2.2, {shard = "caves", in_light = false, hands = "hambat", glow_cnt = 20}))
    assert(r_pend.verb_mask[14] == 0, "#459(b): Pending glowberry eat RPC must mask EAT_GLOWBERRY = 0 (no stack spam!)")
    local r_conf = enc_live.extract_frame(glow_frame(2.6, {shard = "caves", in_light = false, hands = "hambat", glow_cnt = 19}))
    assert(r_conf.verb_mask[14] == 0, "#459(b): Confirmed glowberry eat (glow_rem=60s) must mask EAT_GLOWBERRY = 0")
    local r_still = enc_live.extract_frame(glow_frame(25.0, {shard = "caves", in_light = false, hands = "hambat", glow_cnt = 19}))
    assert(r_still.verb_mask[14] == 0, "#459(b): While glow_rem (~37.6s) > 22s must keep EAT_GLOWBERRY = 0")

    -- (c) Once glow_rem fades <= 22s, holding a lantern/torch OR darkness OR evade_and_escape cleanly permits 1 eat!
    local r_hold_lan = enc_live.extract_frame(glow_frame(45.0, {shard = "caves", in_light = true, hands = "lantern", glow_cnt = 19}))
    assert(r_hold_lan.verb_mask[14] == 1, "#459(c): Holding lantern in caves with glow_rem <= 22s must permit 1 EAT_GLOWBERRY")
    local r_evade = enc_live.extract_frame(glow_frame(45.1, {shard = "caves", in_light = true, hands = "hambat", mode = "evade_and_escape", glow_cnt = 19}))
    assert(r_evade.verb_mask[14] == 1, "#459(c): evade_and_escape in caves with glow_rem <= 22s must permit 1 EAT_GLOWBERRY")

    -- (b2) Fresh encoder with pre-existing client glowberry light (p.glow_rem = 45s) -> MASKED (0) on tick 1!
    local enc_pre = rt_mod.create_encoder(G, {live_glowberry_guard = true})
    local r_pre = enc_pre.extract_frame(glow_frame(1.0, {shard = "caves", in_light = false, hands = "hambat", glow_rem = 45.0, glow_cnt = 20}))
    assert(r_pre.verb_mask[14] == 0, "#459(b2): Pre-existing glowberry light (glow_rem=45s) must mask EAT_GLOWBERRY = 0")

    -- #470: Volt Goat Normal (40) & Charged (41) + all 8 new rev 12 animations!
    local r_vg = enc_sim.extract_frame({
        sim_t = 5.0, lc = "in_game",
        world = {shard = "surface", phase = "day"},
        goal = {mode = "clear_hostiles"},
        p = {x = 0, z = 0, hp = 150, hun = 150, san = 150, hands = "glasscutter", hands_pct = 0.8, head = "dreadstonehat", head_pct = 0.9, body = "armordreadstone", body_pct = 0.9, inv = {}},
        mobs = {
            {id = "vg1", prefab = "lightninggoat", x = 6, z = 0, anim = "walk", can_see = true},
            {id = "vg2", prefab = "lightninggoat", x = 8, z = 0, charged = true, anim = "shock_pst", can_see = true},
            {id = "vg3", prefab = "lightninggoat", x = 10, z = 0, build = "lightning_goat_shocked_build", anim = "taunt_pre", can_see = true},
            {id = "vg4", prefab = "lightninggoat", x = 12, z = 0, anim = "bleet", can_see = true},
        },
        hazards = {}, loot = {},
    })
    assert(r_vg.obs[31] > 1.1, "#471: glasscutter (68 dmg) must encode eq_dmg/60 > 1.1")
    assert(math.abs(r_vg.obs[43] - 0.90) < 1e-4, "#471: dreadstonehat must encode head_abs=0.90")
    assert(math.abs(r_vg.obs[45] - 0.90) < 1e-4, "#471: armordreadstone must encode body_abs=0.90")
    local vg_sp, vg_anim = {}, {}
    for k = 1, 4 do
        local gid = r_vg.slot_guids[k]
        vg_sp[gid] = r_vg.slot_species[k]
        local b = 85 + (k - 1) * 33
        for a = 0, 9 do if r_vg.obs[b + 17 + a] > 0.5 then vg_anim[gid] = a end end
    end
    assert(vg_sp.vg1 == 40 and vg_anim.vg1 == 1, "#470: Normal Volt Goat walk -> species 40, ANIM_MOVE(1)")
    assert(vg_sp.vg2 == 41 and vg_anim.vg2 == 5, "#470: Charged Volt Goat shock_pst -> species 41, ANIM_HIT_FLINCH(5)")
    assert(vg_sp.vg3 == 41 and vg_anim.vg3 == 4, "#470: Shocked-build Volt Goat taunt_pre -> species 41, ANIM_RECOVERY(4)")
    assert(vg_sp.vg4 == 40 and vg_anim.vg4 == 0, "#470: Normal Volt Goat bleet -> species 40, ANIM_IDLE(0)")

    -- #550 (rev 14): Marotter (species 42), is_insulated (obs[69]), and secs_since_last_attack (obs[b+33])
    local r_r14 = enc_sim.extract_frame({
        sim_t = 5.5, lc = "in_game",
        world = {shard = "surface", phase = "day"},
        goal = {mode = "clear_hostiles"},
        p = {x = 0, z = 0, hp = 150, hun = 150, san = 150, is_insulated = true, head = "eyebrellahat", head_pct = 0.9, hands = "orangestaff", hands_pct = 0.8, body = "yellowamulet", body_pct = 0.0, inv = {}},
        mobs = {
            {id = "ot1", prefab = "otter", x = 5, z = 0, anim = "bite", can_see = true},
        },
        hazards = {}, loot = {},
    })
    assert(#r_r14.obs == 965, "#550: rev 14 OBS_DIM must be 965")
    assert(r_r14.obs[69] > 0.5, "#550: is_insulated must encode at obs[69] = 1.0")
    assert(r_r14.slot_species[1] == 42, "#550: Marotter (otter) must encode species 42")
    assert(r_r14.obs[85 + 33] < 1e-4, "#550: attacking Marotter bite must encode secs_since_last_attack = 0.0")

    -- #471: live_craft_guard blocks CRAFT_ARMOR & CRAFT_WEAPON when well-geared, allows when low/bare, keeps default sim parity!
    local enc_cg = rt_mod.create_encoder(G, {live_craft_guard = true})
    local function craft_frame(p_extra)
        local pf = {
            x = 0, z = 0, hp = 150, hun = 150, san = 150,
            hands = p_extra.hands, hands_pct = p_extra.hands_pct or 1.0,
            head = p_extra.head, head_pct = p_extra.head_pct or 0.0,
            body = p_extra.body, body_pct = p_extra.body_pct or 0.0,
            inv = {
                can_craft_head_armor = true, can_craft_body_armor = true, can_craft_weapon = true,
                items = p_extra.items or {},
            },
        }
        return {sim_t = 6.0, lc = "in_game", world = {shard = "surface", phase = "day"}, goal = {mode = "clear_hostiles", allow_craft = true}, p = pf, mobs = {}, hazards = {}, loot = {}}
    end
    -- Full Thulecite Crown + Suit + Glasscutter -> BOTH CRAFT_ARMOR (19) & CRAFT_WEAPON (20) MASKED OFF (0)!
    local rc_full = enc_cg.extract_frame(craft_frame({hands = "glasscutter", hands_pct = 0.8, head = "ruinshat", head_pct = 1.0, body = "armorruins", body_pct = 1.0}))
    assert(rc_full.verb_mask[19] == 0 and rc_full.verb_mask[20] == 0, "#471: Full Thulecite + Glasscutter must mask CRAFT_ARMOR=0 and CRAFT_WEAPON=0")
    -- Sim-parity encoder (default opts=nil) keeps exact sim verb_mask parity (=1)!
    local rc_sim = enc_sim.extract_frame(craft_frame({hands = "glasscutter", hands_pct = 0.8, head = "ruinshat", head_pct = 1.0, body = "armorruins", body_pct = 1.0}))
    assert(rc_sim.verb_mask[19] == 1 and rc_sim.verb_mask[20] == 1, "#471(sim): Default encoder must preserve exact sim CRAFT_ARMOR/WEAPON parity")
    -- Bare head/body WITH partial 30% spare footballhat -> CRAFT_ARMOR still masked OFF (0)!
    local rc_spare = enc_cg.extract_frame(craft_frame({hands = "sword_lunarplant", hands_pct = 0.5, items = {{prefab = "footballhat", pct = 0.30}}}))
    assert(rc_spare.verb_mask[19] == 0 and rc_spare.verb_mask[20] == 0, "#471: Usable 30% spare helmet must mask CRAFT_ARMOR=0")
    -- Low 20% armor + low 10-hit axe + zero spares -> BOTH CRAFT_ARMOR (19) & CRAFT_WEAPON (20) ALLOWED (1)!
    local rc_low = enc_cg.extract_frame(craft_frame({hands = "axe", hands_pct = 0.10, head = "footballhat", head_pct = 0.20}))
    assert(rc_low.verb_mask[19] == 1 and rc_low.verb_mask[20] == 1, "#471: Low 20% armor & 10-hit axe with 0 spares must permit CRAFT_ARMOR=1 & CRAFT_WEAPON=1")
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
      ['WS_AG_HOST', readFileSync(join(outDir, 'scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['WS_COMBAT_HOST', readFileSync(join(outDir, 'scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['WS_COOKING', readFileSync(join(outDir, 'scripts/dst_mcp/cooking.lua'), 'utf8')],
      ['WS_BOSS_ROUTER', readFileSync(join(outDir, 'scripts/dst_mcp/boss_router.lua'), 'utf8')],
      ['WS_UI_MAP', readFileSync(join(outDir, 'scripts/dst_mcp/ui_map_oracle.lua'), 'utf8')],
      ['WS_UI_HUD', readFileSync(join(outDir, 'scripts/dst_mcp/ui_combat_hud.lua'), 'utf8')],
      ['WS_COMBAT_RT', readFileSync(join(outDir, 'scripts/dst_mcp/combat_lua_runtime.lua'), 'utf8')],
      ['WS_COMBAT_SURF_WT', readFileSync(join(outDir, 'scripts/dst_mcp/combat_surface_weights.lua'), 'utf8')],
      ['WS_COMBAT_CAVES_WT', readFileSync(join(outDir, 'scripts/dst_mcp/combat_caves_weights.lua'), 'utf8')],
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
