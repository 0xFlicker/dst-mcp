import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { existsSync, readFileSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { GameBridge } from '../src/bridge.mjs';
import { gameContents } from '../scripts/paths.mjs';
import { operationConsoleRecords, operationLua, scenarios, validateOperation } from '../scripts/server-operations.mjs';
import {
  buildTrialLogEntry,
  createArenaControlApp,
  formatFinishSummary,
  interactiveDemoRunId,
  nextTryNumber,
  parseInteractiveArgs,
} from '../scripts/interactive-trial.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

test('rev 12/14 interactive scenarios validate and compile in server-operations.mjs', () => {
  for (const name of ['werepig', 'tallbird_night', 'lightninggoat', 'lightninggoat_night', 'lightninggoat_charged_night', 'marotter', 'killerbee_swarm']) {
    assert.ok(Object.hasOwn(scenarios, name), `missing scenario ${name}`);
    const req = {
      id: `op-${name}`, op: 'trial_spawn', run_id: 'rl-ab-02', round_id: `rd-${name}`,
      scenario: name, distance: 12, bearing: 0, weapon: 'hambat', armor: 'armorwood',
    };
    const q = validateOperation(req, { trial: true });
    assert.equal(q.scenario, name);
    const src = operationLua(req, { trial: true });
    assert.ok(src.length > 100);
    const recs = operationConsoleRecords(req, { trial: true });
    assert.ok(recs.length >= 1);
  }
  const reset = validateOperation({
    id: 'rst-1', op: 'trial_interactive_reset', run_id: 'rl-ab-02',
    x: 119.72, z: 84.95, weapon: 'hambat', armor: 'armorwood',
  }, { trial: true });
  assert.equal(reset.weapon, 'hambat');
  assert.throws(() => validateOperation({ id: 'bad-1', op: 'trial_interactive_reset', run_id: 'rl-ab-02', x: 10 }, { trial: true }), /both x and z/);
  assert.throws(() => validateOperation({ id: 'bad-2', op: 'trial_interactive_reset', run_id: 'rl-ab-02', weapon: 'cane' }, { trial: true }), /weapon/);
  assert.throws(() => validateOperation({ id: 'bad-3', op: 'trial_interactive_reset', run_id: 'rl-ab-02' }, { trial: false }), /trial manifest/);
});

test('trial_interactive_reset and trial_spawn execute rev 12 fixtures cleanly in Lua 5.1 sandbox', () => {
  const resetSrc = operationLua({
    id: 'rst-live', op: 'trial_interactive_reset', run_id: 'rl-ab-02',
    x: 120, z: 85, weapon: 'hambat', armor: 'armorwood',
  }, { trial: true });
  const goatSrc = operationLua({
    id: 'sp-goat', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-goat',
    scenario: 'lightninggoat_charged_night', distance: 12, bearing: 0, weapon: 'hambat', armor: 'armorwood',
  }, { trial: true });
  const tbNightSrc = operationLua({
    id: 'sp-tbn', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-tbn',
    scenario: 'tallbird_night', distance: 12, bearing: 0, weapon: 'axe', armor: 'armorwood',
  }, { trial: true });
  const wereSrc = operationLua({
    id: 'sp-were', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-were',
    scenario: 'werepig', distance: 12, bearing: 0, weapon: 'axe', armor: 'armorwood',
  }, { trial: true });
  const frankLegacySrc = operationLua({
    id: 'sp-fr-leg', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-fr-leg',
    scenario: 'frankenpig_house', distance: 12, bearing: 0,
  }, { trial: true });
  const frankHambatSrc = operationLua({
    id: 'sp-fr-ham', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-fr-ham',
    scenario: 'frankenpig_house', distance: 12, bearing: 0, weapon: 'hambat', armor: 'armorwood',
  }, { trial: true });
  const marotterSrc = operationLua({
    id: 'sp-otter', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-otter',
    scenario: 'marotter', distance: 12, bearing: 0, weapon: 'axe', armor: 'armorwood',
  }, { trial: true });
  const killerbeeSrc = operationLua({
    id: 'sp-kbees', op: 'trial_spawn', run_id: 'rl-ab-02', round_id: 'rd-kbees',
    scenario: 'killerbee_swarm', distance: 12, bearing: 0, weapon: 'axe', armor: 'armorwood',
  }, { trial: true });

  const harness = `
local packets = {}
local world_ents = {}
local next_guid = 500
local phase = "night"
local ghost = false
local revived_events = 0
local equipped = {}
local itemslots = {}
local world_events = {}
local spawned_log = {}

EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}
FRAMES = 1 / 30
function GetTime() return 100 end
function print(line) packets[#packets + 1] = line end

local last_packet = nil
json = {
  decode = function(s) return CURRENT_Q end,
  encode_compliant = function(t) last_packet = t; return "{}" end,
}
local function run_op(src)
  last_packet = nil
  assert(load(src))()
  assert(last_packet and last_packet.ok == true, "op failed: " .. tostring(last_packet and last_packet.error))
  return last_packet.result
end

local function make_item(prefab)
  next_guid = next_guid + 1
  local it = {
    GUID = next_guid, prefab = prefab, valid = true, fuel = 0.5,
    IsValid = function(self) return self.valid end,
    Remove = function(self) self.valid = false end,
    HasTag = function(_, tg) return tg == "_inventoryitem" end,
    components = {
      fueled = {SetPercent = function(self, p) self.pct = p end},
      stackable = {SetStackSize = function(self, n) self.n = n end},
      armor = {SetPercent = function(self, p) self.pct = p end},
    },
  }
  return it
end

local function make_mob(prefab)
  next_guid = next_guid + 1
  local m
  m = {
    GUID = next_guid, prefab = prefab, valid = true, x = 0, z = 0, charged = false, were_time = nil,
    IsValid = function(self) return self.valid end,
    Remove = function(self) self.valid = false end,
    HasTag = function(self, tg) return false end,
    ListenForEvent = function() end,
    Transform = {
      SetPosition = function(self, x, y, z) m.x, m.z = x, z end,
      GetWorldPosition = function() return m.x, 0, m.z end,
    },
    components = {
      health = {IsDead = function() return false end},
      combat = {SetTarget = function(_, t) m.target = t end},
      childspawner = {StopSpawning = function() end, TakeOwnership = function() end, SetMaxChildren = function() end},
      spawner = {
        occupied = false,
        TakeOwnership = function(self) self.owned = true end,
        GoHome = function(self) self.occupied = true end,
        IsOccupied = function(self) return self.occupied end,
      },
      pickable = {Regen = function() end},
      werebeast = {SetWere = function(_, dur) m.were_time = dur or -1 end},
    },
    MakeFrankenPig = function(self) self.franken = true end,
    setcharged = function(self, instant) self.charged = true; self.charged_instant = instant end,
  }
  if prefab == "pighouse" then m.franken = true end
  world_ents[#world_ents + 1] = m
  return m
end

SPECIAL_EVENTS = {HALLOWED_NIGHTS = "hallowed_nights"}
function IsSpecialEventActive() return false end

function SpawnPrefab(prefab)
  spawned_log[#spawned_log + 1] = prefab
  if prefab == "lightninggoat" or prefab == "tallbird" or prefab == "tallbirdnest" or prefab == "pigman" or prefab == "pighouse" or prefab == "otter" or prefab == "killerbee" then
    return make_mob(prefab)
  end
  return make_item(prefab)
end

local player
player = {
  GUID = 1, prefab = "wilson", x = 10, z = 20, hp = 35, penalty = 0.25,
  IsValid = function() return true end,
  HasTag = function(_, tg) return tg == "player" or (tg == "playerghost" and ghost) end,
  ListenForEvent = function() end,
  RemoveEventCallback = function() end,
  PushEvent = function(_, ev) if ev == "respawnfromghost" then revived_events = revived_events + 1; ghost = false end end,
  Transform = {GetWorldPosition = function(self) return player.x, 0, player.z end},
  Physics = {Stop = function() end, Teleport = function(_, x, y, z) player.x, player.z = x, z end},
  sg = {GoToState = function() end},
  components = {
    health = {
      currenthealth = 35,
      IsDead = function() return ghost end,
      SetPenalty = function(_, v) player.penalty = v end,
      SetPercent = function(_, p) player.hp = 150 * p; player.components.health.currenthealth = player.hp end,
    },
    hunger = {SetPercent = function(_, p) player.hun = 150 * p end},
    sanity = {SetPercent = function(_, p) player.san = 200 * p end},
    temperature = {SetTemperature = function(_, t) player.temp = t end},
    moisture = {SetPercent = function(_, m) player.moist = m end},
    freezable = {Unfreeze = function() end},
    burnable = {IsBurning = function() return false end, Extinguish = function() end},
    combat = {SetTarget = function() end, DropTarget = function() end},
    inventory = {
      itemslots = itemslots,
      GetActiveItem = function() return nil end,
      SetActiveItem = function() end,
      GetOverflowContainer = function() return nil end,
      GetEquippedItem = function(_, slot) return equipped[slot] end,
      Unequip = function(_, slot) local it = equipped[slot]; equipped[slot] = nil; return it end,
      RemoveItemBySlot = function(_, slot) itemslots[slot] = nil end,
      GiveItem = function(_, it) itemslots[#itemslots + 1] = it end,
      Equip = function(_, it)
        local slot = (it.prefab == "armorwood") and "body"
          or ((it.prefab == "footballhat" or it.prefab == "eyebrellahat") and "head")
          or "hands"
        for k, v in pairs(itemslots) do if v == it then itemslots[k] = nil; break end end
        if equipped[slot] then itemslots[#itemslots + 1] = equipped[slot] end
        equipped[slot] = it
      end,
    },
  },
}

AllPlayers = {player}
TheNet = {GetSessionIdentifier = function() return "W1" end, IsOnlineMode = function() return true end, ListSnapshots = function() return {} end}
TheWorld = {
  ismastersim = true,
  state = {cycles = 0, phase = phase, season = "autumn"},
  PushEvent = function(_, ev, val)
    world_events[#world_events + 1] = {ev, val}
    if ev == "ms_setphase" then TheWorld.state.phase = val end
  end,
  Map = {IsPassableAtPoint = function() return true end},
  Pathfinder = {IsClear = function() return true end},
}
TheSim = {FindEntities = function() return world_ents end}

-- Seed leftover junk mob & dropped item that reset MUST clean up.
local leftover_mob = make_mob("tallbird")
leftover_mob.HasTag = function(_, tg) return tg == "hostile" end
local leftover_drop = make_item("meat")
world_ents[#world_ents + 1] = leftover_drop

-- 1. Interactive reset clears junk, restores day phase, full HP/penalty=0, baseline (120,85), equips hambat + armorwood.
CURRENT_Q = {id = "rst-live", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "hambat", armor = "armorwood"}
run_op(RESET_SRC)
assert(leftover_mob.valid == false, "leftover mob must be removed")
assert(leftover_drop.valid == false, "leftover drop must be removed")
assert(player.x == 120 and player.z == 85, "player must teleport to baseline")
assert(player.hp == 150 and player.penalty == 0, "HP and penalty must reset")
assert(TheWorld.state.phase == "day", "reset must restore day phase")
assert(equipped.hands and equipped.hands.prefab == "hambat", "hambat must be equipped")
assert(equipped.body and equipped.body.prefab == "armorwood", "armorwood must be equipped")

-- 2. Spawn lightninggoat_charged_night -> equips eyebrellahat, gives lantern+torch, sets night, charges goat!
world_ents = {}
CURRENT_Q = {id = "sp-goat", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-goat",
  scenario = "lightninggoat_charged_night", distance = 12, bearing = 0, weapon = "hambat", armor = "armorwood", prefabs = {"lightninggoat"}}
run_op(GOAT_SRC)
assert(TheWorld.state.phase == "night", "lightninggoat_charged_night must switch to night")
assert(equipped.head and equipped.head.prefab == "eyebrellahat", "eyebrellahat must be equipped in HEAD")
assert(equipped.body and equipped.body.prefab == "armorwood", "armorwood must remain in BODY")
assert(equipped.hands and equipped.hands.prefab == "hambat", "hambat must remain in HANDS")
local goat = world_ents[1]
assert(goat and goat.prefab == "lightninggoat" and goat.charged == true and goat.charged_instant == true, "lightninggoat must be instantly charged")

-- 3. Interactive reset while ghost triggers respawnfromghost cleanly without failing!
ghost = true
CURRENT_Q = {id = "rst-ghost", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "axe", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-ghost"))
assert(revived_events == 1, "ghost Wilson must trigger respawnfromghost")
assert(TheWorld.state.phase == "day", "reset after ghost must restore day phase")
assert(goat.valid == false, "previous goat must be removed by reset")

-- 4. Second reset now that Wilson is alive -> equips axe, then spawn tallbird_night!
world_ents = {}
CURRENT_Q = {id = "rst-2", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "axe", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-2"))
assert(equipped.head == nil, "eyebrellahat must be cleared on reset")
assert(equipped.hands.prefab == "axe", "axe must be equipped")
CURRENT_Q = {id = "sp-tbn", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-tbn",
  scenario = "tallbird_night", distance = 12, bearing = 0, weapon = "axe", armor = "armorwood", prefabs = {"tallbird"}}
run_op(TBN_SRC)
assert(TheWorld.state.phase == "night", "tallbird_night must switch to night")
local has_torch, has_lantern = false, false
for _, it in pairs(itemslots) do
  if it.prefab == "torch" then has_torch = true end
  if it.prefab == "lantern" then has_lantern = true end
end
assert(has_torch and has_lantern, "tallbird_night must supply torch and lantern")

-- 5. Reset + spawn werepig -> SetWere(300)!
CURRENT_Q = {id = "rst-3", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "axe", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-3"))
assert(player.moist == 0, "reset must clear moisture via SetPercent(0)")
world_ents = {}
CURRENT_Q = {id = "sp-were", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-were",
  scenario = "werepig", distance = 12, bearing = 0, weapon = "axe", armor = "armorwood", prefabs = {"pigman"}}
run_op(WERE_SRC)
assert(world_ents[1] and world_ents[1].were_time == 300, "werepig must call SetWere(300)")

-- 6. frankenpig_house with explicit weapon="hambat" skips hardcoded extra spear; legacy (weapon=nil) keeps spear!
CURRENT_Q = {id = "rst-4", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "hambat", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-4"))
world_ents = {}
CURRENT_Q = {id = "sp-fr-ham", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-fr-ham",
  scenario = "frankenpig_house", distance = 12, bearing = 0, weapon = "hambat", armor = "armorwood", prefabs = {"pigman"}}
run_op(FRANK_HAMBAT_SRC)
assert(equipped.hands and equipped.hands.prefab == "hammer", "frankenpig_house must equip hammer")
local inv_counts = {}
for _, it in pairs(itemslots) do inv_counts[it.prefab] = (inv_counts[it.prefab] or 0) + 1 end
assert(inv_counts.hambat == 1 and (inv_counts.spear or 0) == 0, "explicit weapon=hambat must not spawn extra spear")

CURRENT_Q = {id = "rst-5", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "axe", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-5"))
world_ents = {}
CURRENT_Q = {id = "sp-fr-leg", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-fr-leg",
  scenario = "frankenpig_house", distance = 12, bearing = 0, prefabs = {"pigman"}}
run_op(FRANK_LEGACY_SRC)
assert(equipped.hands and equipped.hands.prefab == "hammer", "legacy frankenpig_house must equip hammer")
local leg_counts = {}
for _, it in pairs(itemslots) do leg_counts[it.prefab] = (leg_counts[it.prefab] or 0) + 1 end
assert(leg_counts.spear == 1, "legacy frankenpig_house without weapon must preserve default spear")

-- 7. rev 14: marotter spawns otter + gives 2x meat in Wilson's inventory, and reset sweeps otter cleanly!
CURRENT_Q = {id = "rst-6", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "axe", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-6"))
world_ents = {}
CURRENT_Q = {id = "sp-otter", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-otter",
  scenario = "marotter", distance = 12, bearing = 0, weapon = "axe", armor = "armorwood", prefabs = {"otter"}}
run_op(MAROTTER_SRC)
assert(world_ents[1] and world_ents[1].prefab == "otter", "marotter must spawn otter")
local meat_stack = 0
for _, it in pairs(itemslots) do
  if it.prefab == "meat" then meat_stack = meat_stack + (it.components.stackable.n or 1) end
end
assert(meat_stack == 2, "marotter must supply 2x meat in Wilson's inventory, got " .. tostring(meat_stack))

-- 8. rev 14: reset sweeps otter, then killerbee_swarm spawns 3x pre-aggroed killerbee!
local prev_otter = world_ents[1]
CURRENT_Q = {id = "rst-7", op = "trial_interactive_reset", run_id = "rl-ab-02", x = 120, z = 85, weapon = "axe", armor = "armorwood"}
run_op(RESET_SRC:gsub("rst%-live", "rst-7"))
assert(prev_otter.valid == false, "trial_interactive_reset must sweep leftover otter")
world_ents = {}
CURRENT_Q = {id = "sp-kbees", op = "trial_spawn", run_id = "rl-ab-02", round_id = "rd-kbees",
  scenario = "killerbee_swarm", distance = 12, bearing = 0, weapon = "axe", armor = "armorwood", prefabs = {"killerbee", "killerbee", "killerbee"}}
run_op(KILLERBEE_SRC)
assert(#world_ents == 3, "killerbee_swarm must spawn 3 killerbees")
for i = 1, 3 do
  assert(world_ents[i].prefab == "killerbee" and world_ents[i].target == player, "killerbee #" .. i .. " must be pre-aggroed onto Wilson")
end
`;

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [k, v] of [
      ['RESET_SRC', resetSrc], ['GOAT_SRC', goatSrc], ['TBN_SRC', tbNightSrc],
      ['WERE_SRC', wereSrc], ['FRANK_LEGACY_SRC', frankLegacySrc], ['FRANK_HAMBAT_SRC', frankHambatSrc],
      ['MAROTTER_SRC', marotterSrc], ['KILLERBEE_SRC', killerbeeSrc],
    ]) {
      lua.lua_pushstring(state, to_luastring(v));
      lua.lua_setglobal(state, to_luastring(k));
    }
    const status = lauxlib.luaL_dostring(state, to_luastring(harness));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));
  } finally {
    lua.lua_close(state);
  }
});

test('GameBridge.setDemoRecord supports schema=combat while preserving default arena shape', () => {
  const bridge = new GameBridge();
  const arena = bridge.setDemoRecord({ active: true, run_id: 'ag-1', source: 'human', hz: 20 });
  assert.deepEqual(arena, { active: true, run_id: 'ag-1', source: 'human', hz: 20 });

  const combat = bridge.setDemoRecord({ active: true, run_id: 'human-werepig-axe-try1', source: 'human', hz: 20, schema: 'combat' });
  assert.deepEqual(combat, { active: true, run_id: 'human-werepig-axe-try1', source: 'human', hz: 20, schema: 'combat' });

  assert.throws(() => bridge.setDemoRecord({ active: true, run_id: 'bad', schema: 'invalid' }), /schema/i);

  const stopped = bridge.setDemoRecord({ active: false });
  assert.deepEqual(stopped, { active: false, run_id: null, source: 'human', hz: 20 });
});

test('modmain passive demo recorder captures full combat_v2 frames when schema=combat', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform) ? gameContents() : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    assert.equal(process.env.DST_GAME_DIR, undefined, `Missing DST scripts.zip: ${archive}`);
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(entry.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const luaHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 10, 100
local tick, demo_task = nil, nil
local exchange_cb, exchange_body = nil, nil
local demo_batches = {}
local postinit = nil
local function noop() end

local axe_item = {GUID = 201, prefab = "axe", IsValid = function() return true end, HasTag = function() return false end,
  replica = {inventoryitem = {classified = {percentused = {value = function() return 95 end}}}}}
local armor_item = {GUID = 202, prefab = "armorwood", IsValid = function() return true end, HasTag = function() return false end,
  replica = {inventoryitem = {classified = {percentused = {value = function() return 100 end}}}}}

local player_ent = {
  GUID = 1001, prefab = "wilson",
  IsValid = function() return true end,
  HasTag = function(_, tg) return tg == "moving" end,
  IsInLight = function() return true end,
  LightWatcher = {GetLightValue = function() return 0.9 end},
  Transform = {GetWorldPosition = function() return 120.0, 0, 85.0 end, GetRotation = function() return 0 end},
  AnimState = {IsCurrentAnimation = function(_, n) return n == "run_loop" end, GetCurrentAnimationFrame = function() return 4 end},
  GetDisplayName = function() return "Wilson" end,
  components = {playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
  replica = {
    health = {GetCurrent = function() return 150 end, Max = function() return 150 end},
    hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end},
    sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end},
    combat = {CanTarget = function() return true end},
    inventory = {
      GetEquips = function() return {hands = axe_item, body = armor_item} end,
      GetEquippedItem = function(_, slot) if slot == "hands" then return axe_item elseif slot == "body" then return armor_item end end,
      GetItems = function() return {} end,
      GetActiveItem = function() return nil end,
      IsFull = function() return false end,
    },
  },
}

local werepig_ent = {
  GUID = 4001, prefab = "pigman",
  IsValid = function() return true end,
  HasTag = function(_, tg) return tg == "werepig" or tg == "hostile" or tg == "monster" end,
  GetPhysicsRadius = function() return 0.5 end,
  Transform = {GetWorldPosition = function() return 132.0, 0, 85.0 end, GetRotation = function() return 180 end},
  AnimState = {IsCurrentAnimation = function(_, n) return n == "run_loop" end, GetCurrentAnimationFrame = function() return 2 end},
  replica = {combat = {GetTarget = function() return player_ent end}},
}

local G = {
  pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
  math = math, table = table, tostring = tostring, type = type, json = jsonenv,
  GetStaticTime = function() return clock end,
  GetTimeRealSeconds = function() return clock end,
  walltime = function() real_clock = real_clock + 0.05; return real_clock end,
  OnNetworkDisconnect = function(...) return ... end,
  EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
  RPC = {DirectWalking = 1, StopWalking = 2, AttackButton = 5},
  ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}},
  AllRecipes = {},
  SendRPCToServer = function() return true end,
  TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
  TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "rl-ab-02" end},
  TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
  TheWorld = {state = {cycles = 0, time = 0.2, phase = "day", season = "autumn"}, HasTag = function() return false end},
  ThePlayer = player_ent,
  Ents = {[1001] = player_ent, [4001] = werepig_ent},
  TheGlobalInstance = {
    components = {},
    AddComponent = function(self, name) self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
    DoStaticPeriodicTask = function(_, period, fn)
      if period == 0.05 then demo_task = fn; return {Cancel = function() demo_task = nil end}
      elseif period == 0.25 then tick = fn end
      return {Cancel = noop}
    end,
  },
  TheSim = {
    FindEntities = function() return {player_ent, werepig_ent} end,
    QueryServer = function(_, url, cb, method, payload)
      if url == "http://127.0.0.1:8766/exchange" then exchange_cb, exchange_body = cb, payload
      elseif url == "http://127.0.0.1:8766/demo" then demo_batches[#demo_batches + 1] = payload; if cb then cb('{"ok":true}', true, 200) end
      else error("Unexpected URL: " .. tostring(url)) end
    end,
  },
}

local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
env.modimport = function(path)
  local modules = {
    ["scripts/dst_mcp/recorder.lua"] = RECORDER_SOURCE,
    ["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE,
    ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE,
    ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE,
    ["scripts/dst_mcp/ag_host.lua"] = DST_AG_HOST_SOURCE,
    ["scripts/dst_mcp/combat_host.lua"] = DST_COMBAT_HOST_SOURCE,
    ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE,
  }
  return assert(load(assert(modules[path], path), "@mod/" .. path, "t", env))()
end
assert(load(DST_MOD_SOURCE, "@mod/modmain.lua", "t", env))()
postinit()

local function do_exchange(demo_cfg)
  clock = clock + 0.25
  tick()
  local req = jsonenv.decode(exchange_body)
  exchange_cb(jsonenv.encode_compliant({ack_seq = req.seq, control = {bridge_id = "t", intent = "release"}, demo_record = demo_cfg}), true, 200)
end

do_exchange({active = true, run_id = "human-werepig-axe-try1", source = "human", hz = 20, schema = "combat"})
assert(demo_task ~= nil)
G.SendRPCToServer(G.RPC.AttackButton, werepig_ent, true)
clock = clock + 0.05
demo_task()
do_exchange({active = false})
assert(#demo_batches == 1)
TEST_COMBAT_DEMO_BATCH = demo_batches[1]
`;

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['RECORDER_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/recorder.lua'), 'utf8')],
      ['DST_CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DST_CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DST_RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DST_AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['DST_COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(state, to_luastring(source));
      lua.lua_setglobal(state, to_luastring(name));
    }
    const status = lauxlib.luaL_dostring(state, to_luastring(luaHarness));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));
    lua.lua_getglobal(state, to_luastring('TEST_COMBAT_DEMO_BATCH'));
    const batch = JSON.parse(to_jsstring(lua.lua_tolstring(state, -1)));
    assert.equal(batch.run_id, 'human-werepig-axe-try1');
    assert.equal(batch.frames.length, 1);
    const f = batch.frames[0];
    assert.equal(f.schema_version, 'combat_v2');
    assert.equal(f.p.hands, 'axe');
    assert.equal(f.mobs.length, 1);
    assert.equal(f.mobs[0].prefab, 'pigman');
    assert.equal(f.mobs[0].werepig, true);
    assert.equal(f.rpcs.length, 1);
  } finally {
    lua.lua_close(state);
  }
});

test('interactive-trial helpers format run IDs, auto-increment try numbers, parse CLI args, and build crisp summaries', async () => {
  assert.equal(interactiveDemoRunId({ mode: 'human', scenario: 'werepig', weapon: 'axe', tryNum: 1 }), 'human-werepig-axe-try1');
  assert.equal(interactiveDemoRunId({ mode: 'human', scenario: 'werepig', weapon: 'hambat', tryNum: 2 }), 'human-werepig-hambat-try2');
  assert.equal(interactiveDemoRunId({ mode: 'ai', scenario: 'lightninggoat_charged_night', weapon: 'hambat', tryNum: 3 }), 'ai-lightninggoat_charged_night-hambat-try3');
  assert.throws(() => interactiveDemoRunId({ mode: 'human', scenario: 'bogus', weapon: 'axe', tryNum: 1 }), /Unknown scenario/);
  assert.throws(() => interactiveDemoRunId({ mode: 'human', scenario: 'werepig', weapon: 'ruins_bat', tryNum: 1 }), /Unsupported weapon/);

  const parsed = parseInteractiveArgs(['spawn', '--scenario', 'werepig', '--mode', 'human', '--weapon', 'hambat', '--try', '2', '--record']);
  assert.equal(parsed.command, 'spawn');
  assert.equal(parsed.scenario, 'werepig');
  assert.equal(parsed.weapon, 'hambat');
  assert.equal(parsed.tryNum, 2);
  assert.equal(parsed.record, true);

  const dir = await mkdtemp(join(tmpdir(), 'dst-interactive-log-'));
  try {
    const logPath = join(dir, 'trial_log.jsonl');
    assert.equal(await nextTryNumber(logPath, { mode: 'human', scenario: 'werepig', weapon: 'axe' }), 1);
    await writeFile(logPath, [
      JSON.stringify({ mode: 'human', scenario: 'werepig', weapon: 'axe', try: 1 }),
      JSON.stringify({ mode: 'human', scenario: 'werepig', weapon: 'axe', try: 3 }),
      JSON.stringify({ mode: 'human', scenario: 'werepig', weapon: 'hambat', try: 1 }),
    ].join('\n') + '\n');
    assert.equal(await nextTryNumber(logPath, { mode: 'human', scenario: 'werepig', weapon: 'axe' }), 4);
    assert.equal(await nextTryNumber(logPath, { mode: 'human', scenario: 'werepig', weapon: 'hambat' }), 2);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }

  const entry = buildTrialLogEntry({
    round: {
      scenario: 'werepig', mode: 'human', weapon: 'hambat', armor: 'armorwood', try: 2,
      round_id: 'it-werepig-t2-abc', demo_run_id: 'human-werepig-hambat-try2', required_kills: 1,
    },
    observed: {
      lifecycle: 'in_game',
      observation: {
        player: { health: { current: 142.5 } },
        inventory: { equipped: { hands: { prefab: 'hambat', perish_percent: 0.96 }, body: { prefab: 'armorwood', percent: 0.91 } } },
      },
    },
    serverScore: { kills: 1, hits: 1, damage: 7.5, elapsed: 11.2, player_dead: false },
    demoStats: { frames: 224, rpcs: 95 },
    demoPath: join(project, '.local', 'human-demos', 'human-werepig-hambat-try2.jsonl'),
    verdict: 'keep',
    note: 'clean 2-hit kite',
  });
  assert.equal(entry.outcome, 'win');
  assert.equal(entry.demo_path, '.local/human-demos/human-werepig-hambat-try2.jsonl');
  const line = formatFinishSummary(entry);
  assert.match(line, /^\[finish\] human werepig \(hambat\) #2 \[keep\] WIN \| HP=142\.5\/150 armor=91% kills=1\/1 hits=1 dmg=7\.5 t=11\.2s \| demo=\.local\/human-demos\/human-werepig-hambat-try2\.jsonl \(224f, 95 rpcs\) \| note="clean 2-hit kite"$/);
});

test('interactive arena control HTTP server enforces loopback non-browser security and typed op whitelist', async () => {
  const server = new EventEmitter();
  const seenOps = [];
  server.request = async op => { seenOps.push(op); return { echoed: op.op, run_id: op.run_id }; };
  const manifest = { run_id: 'rl-ab-02', storage_root: '/tmp/fake', baseline: { player: { x: 120, z: 85 } } };
  const app = createArenaControlApp({ manifest, server, bridgePort: 8766, controlPort: 0 });
  const listener = await new Promise(resolveListen => {
    const s = app.listen(0, '127.0.0.1', () => resolveListen(s));
  });
  const port = listener.address().port;
  // Recreate with exact bound port for strict Host validation check.
  await new Promise(r => listener.close(() => r()));
  const strictApp = createArenaControlApp({ manifest, server, bridgePort: 8766, controlPort: port });
  const strictListener = await new Promise(resolveListen => {
    const s = strictApp.listen(port, '127.0.0.1', () => resolveListen(s));
  });
  try {
    const base = `http://127.0.0.1:${port}`;
    const health = await (await fetch(`${base}/health`)).json();
    assert.equal(health.ok, true);
    assert.equal(health.run_id, 'rl-ab-02');

    // Reject browser Origin header.
    const cors = await fetch(`${base}/health`, { headers: { origin: 'https://evil.example' } });
    assert.equal(cors.status, 403);

    // Reject arbitrary lua op.
    const badOp = await fetch(`${base}/op`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ op: 'lua', source: 'c_godmode()' }),
    });
    assert.equal(badOp.status, 400);

    // Accept whitelisted typed trial_interactive_reset and pin manifest.run_id.
    const goodOp = await (await fetch(`${base}/op`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ op: 'trial_interactive_reset', run_id: 'hijack-attempt', x: 120, z: 85, weapon: 'hambat' }),
    })).json();
    assert.equal(goodOp.ok, true);
    assert.equal(seenOps.length, 1);
    assert.equal(seenOps[0].run_id, 'rl-ab-02');
    assert.equal(seenOps[0].weapon, 'hambat');
  } finally {
    await new Promise(r => strictListener.close(() => r()));
  }
});
