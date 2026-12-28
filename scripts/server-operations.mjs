// Fixed server-console operations for the owned local development server.
// This module never accepts Lua source from its caller.
import { provisionPrograms, provisionScenarios } from './provision-fixtures.mjs';

export const CONTROL_MARKER = 'DST_MCP_CONTROL:';
export const TRIAL_MARKER = 'DST_MCP_TRIAL:';
const solitarySpecies = ['crawlinghorror', 'terrorbeak', 'knight', 'bishop', 'rook'];
export const passageScenarios = Object.freeze({
  frog_pin: ['frog', 'frog', 'frog'],
  hound_lunge: ['hound'],
  nightmare_mixed: ['crawlinghorror', 'terrorbeak'],
  nightmare_beaks: ['terrorbeak', 'terrorbeak'],
  nightmare_three: ['crawlinghorror', 'terrorbeak', 'terrorbeak'],
  nightmare_safe: ['terrorbeak'],
  nightmare_ignore: ['terrorbeak'],
});
export const scenarios = Object.freeze({
  spider: ['spider'],
  spiders: ['spider', 'spider', 'spider'],
  spider_warrior: ['spider', 'spider', 'spider_warrior'],
  spider_hider: ['spider_hider'],
  spider_spitter: ['spider_spitter'],
  spider_dropper: ['spider_dropper'],
  cave_spiders: ['spider_hider', 'spider_spitter', 'spider_dropper'],
  tallbird: ['tallbird'],
  tallbird_engaged: ['tallbird'],
  tallbird_night: ['tallbird'],
  beefalo: ['beefalo'],
  beefalo_pair: ['beefalo', 'beefalo'],
  beefalo_pair_dusk: ['beefalo', 'beefalo'],
  frankenpig_house: ['pigman'],
  werepig: ['pigman'],
  lightninggoat: ['lightninggoat'],
  lightninggoat_night: ['lightninggoat'],
  lightninggoat_charged_night: ['lightninggoat'],
  bunnyman: ['bunnyman'],
  bunnyman_pair: ['bunnyman', 'bunnyman'],
  slurtle: ['slurtle'],
  worm: ['worm'],
  worm_wave: ['worm', 'worm', 'worm'],
  monkey_nightmare: ['monkey'],
  monkey_pack: ['monkey', 'monkey', 'monkey'],
  hound: ['hound'],
  hound_wave: ['hound', 'hound', 'firehound', 'icehound'],
  firehound: ['firehound'],
  icehound: ['icehound'],
  slurper: ['slurper'],
  bat: ['bat'],
  merm: ['merm'],
  frog: ['frog'],
  bee_group: ['bee', 'killerbee', 'killerbee'],
  killerbee_swarm: ['killerbee', 'killerbee', 'killerbee'],
  marotter: ['otter'],
  evade_ruins: ['bishop_nightmare', 'rook_nightmare', 'monkey', 'monkey'],
  low_armor_craft: ['tallbird'],
  low_dur_weapon: ['tallbird'],
  beefalo_meat_hunt: ['beefalo'],
  long_wave_gauntlet: ['spider', 'spider_warrior', 'hound', 'firehound', 'worm'],
  ...Object.fromEntries(solitarySpecies.flatMap(prefab => [
    [prefab, [prefab]], [`${prefab}_pair`, [prefab, prefab]], [`${prefab}_trio`, [prefab, prefab, prefab]],
  ])),
  shadow_pair: ['crawlinghorror', 'terrorbeak'],
  shadow_trio: ['crawlinghorror', 'crawlinghorror', 'terrorbeak'],
  clockwork_pair: ['knight', 'bishop'],
  clockwork_trio: ['knight', 'bishop', 'rook'],
});

export const isSanityShadow = prefab => prefab === 'crawlinghorror' || prefab === 'terrorbeak';
export const isClockwork = prefab => ['knight', 'bishop', 'rook', 'knight_nightmare', 'bishop_nightmare', 'rook_nightmare'].includes(prefab);
export const isEvadeScenario = scenario => scenario === 'evade_ruins';
export const trialWeapons = Object.freeze(['axe', 'spear', 'hambat']);
export const trialArmors = Object.freeze(['armorwood', 'footballhat']);

const idPattern = /^[A-Za-z0-9_-]{1,100}$/;
export function validateOperation(input, { trial = false } = {}) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Supply a typed server operation.');
  const q = { ...input };
  if (!idPattern.test(q.id ?? '')) throw new Error('Operation id must contain 1–100 letters, digits, underscores or dashes.');
  const fields = {
    status: [], snapshots: [], checkpoint: [], shutdown: [],
    rollback: ['world_id', 'snapshot_id'],
    trial_prepare: ['run_id', 'weapon', 'armor'], trial_resume: ['run_id'],
    trial_place_arena: ['run_id'],
    trial_interactive_reset: ['run_id', 'x', 'z', 'weapon', 'armor'],
    trial_passage_kit: ['run_id', 'scenario'],
    trial_spawn: ['run_id', 'round_id', 'scenario', 'distance', 'bearing', 'comparison_weapon', 'weapon', 'armor'],
    trial_score: ['run_id', 'round_id'], trial_end: ['run_id', 'round_id'],
    trial_provision_setup: ['run_id', 'round_id', 'scenario', 'bearing'],
    trial_provision_score: ['run_id', 'round_id'], trial_provision_end: ['run_id', 'round_id'],
  }[q.op];
  if (!fields) throw new Error(`Unsupported server operation: ${q.op}`);
  for (const key of Object.keys(q)) if (!['id', 'op', ...fields].includes(key)) throw new Error(`Unexpected ${q.op} field: ${key}`);
  if (q.op.startsWith('trial_') && !trial) throw new Error('Fixture operations require a verified trial manifest.');
  if (q.op === 'rollback') {
    if (!idPattern.test(q.world_id ?? '') || !Number.isInteger(q.snapshot_id) || q.snapshot_id <= 0) throw new Error('Rollback requires an observed world_id and positive snapshot_id.');
  }
  if (q.op.startsWith('trial_') && !idPattern.test(q.run_id ?? '')) throw new Error('Trial run_id is required.');
  if (fields.includes('round_id') && !idPattern.test(q.round_id ?? '')) throw new Error('Trial round_id is required.');
  if (fields.includes('bearing') && (!Number.isFinite(q.bearing) || q.bearing < 0 || q.bearing >= 360)) {
    throw new Error('Fixture bearing must be within 0–359 degrees.');
  }
  if (q.op === 'trial_provision_setup' && !Object.hasOwn(provisionScenarios, q.scenario)) throw new Error('Unknown provision scenario.');
  if (q.op === 'trial_passage_kit' && !Object.hasOwn(passageScenarios, q.scenario)) throw new Error('Unknown passage scenario.');
  if (q.op === 'trial_prepare' || q.op === 'trial_interactive_reset') {
    if (q.weapon !== undefined && !trialWeapons.includes(q.weapon)) throw new Error('Trial weapon must be axe, spear, or hambat.');
    if (q.armor !== undefined && !trialArmors.includes(q.armor)) throw new Error('Trial armor must be armorwood or footballhat.');
  }
  if (q.op === 'trial_interactive_reset') {
    if ((q.x === undefined) !== (q.z === undefined)) throw new Error('Interactive reset requires both x and z, or neither.');
    if (q.x !== undefined && (!Number.isFinite(q.x) || !Number.isFinite(q.z) || Math.abs(q.x) > 10000 || Math.abs(q.z) > 10000)) {
      throw new Error('Interactive reset coordinates must be finite within ±10000.');
    }
  }
  if (q.op === 'trial_spawn') {
    if (!Object.hasOwn(scenarios, q.scenario) && !Object.hasOwn(passageScenarios, q.scenario)) throw new Error('Unknown combat scenario.');
    if (!Number.isFinite(q.distance) || q.distance < 10 || q.distance > 24) throw new Error('Fixture distance must be within 10–24 units.');
    if (q.weapon !== undefined && !trialWeapons.includes(q.weapon)) throw new Error('Trial weapon must be axe, spear, or hambat.');
    if (q.armor !== undefined && !trialArmors.includes(q.armor)) throw new Error('Trial armor must be armorwood or footballhat.');
    if (q.comparison_weapon !== undefined && (!['axe', 'spear', 'hambat'].includes(q.comparison_weapon)
      || !['spider', 'spiders', 'spider_warrior', 'tallbird', 'tallbird_engaged', 'beefalo', 'beefalo_pair', 'beefalo_pair_dusk'].includes(q.scenario)
      || q.scenario.startsWith('beefalo_pair') && q.comparison_weapon !== 'axe')) throw new Error('Unsupported recovery-comparison weapon or scenario.');
    q.prefabs = passageScenarios[q.scenario] ?? scenarios[q.scenario];
  }
  return q;
}

const common = `
local function worldid() return TheNet:GetSessionIdentifier() end
local function player()
  assert(TheWorld and TheWorld.ismastersim, "Owning master world is unavailable")
  assert(#AllPlayers == 1, "Exactly one connected survivor is required")
  local p = AllPlayers[1]
  assert(p.prefab == "wilson" and not p:HasTag("playerghost") and not p.components.health:IsDead(), "A living Wilson is required")
  return p
end
local function settings()
  TheWorld:PushEvent("ms_setautosaveenabled", false)
  TheWorld:PushEvent("ms_setworldresettime", {time = 0})
end
local function trial()
  local state = rawget(_G, "_DST_MCP_TRIAL")
  assert(state and state.run_id == q.run_id, "Trial identity is not armed in this world")
  return state
end
local function summary(restoration)
  local p = #AllPlayers == 1 and AllPlayers[1] or nil
  local value = {world_id = worldid(), day = TheWorld.state.cycles + 1, phase = TheWorld.state.phase,
    season = TheWorld.state.season, players = #AllPlayers, prefab = p and p.prefab or nil,
    ghost = p and p:HasTag("playerghost") or false}
  if restoration then
    local saves = TheNet:ListSnapshots(worldid(), TheNet:IsOnlineMode(), 1)
    value.current_snapshot_id = saves and saves[1] and saves[1].snapshot_id or nil
    value.health = p and p.components.health and p.components.health.currenthealth or nil
    local inventory = p and p.components.inventory
    if inventory then
      local hand = inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
      value.hands = hand and hand.prefab or nil
      value.main_slots_used = 0
      for _ in pairs(inventory.itemslots) do value.main_slots_used = value.main_slots_used + 1 end
    end
  end
  return value
end
local function snapshots(done)
  local source = TheNet:ListSnapshots(worldid(), TheNet:IsOnlineMode(), 10)
  assert(type(source) == "table", "Native snapshot enumeration is unavailable")
  local result, pending, failed = {}, #source, false
  if pending == 0 then done({world_id = worldid(), snapshots = result}); return end
  for i, record in ipairs(source) do
    assert(record.snapshot_id and record.world_file, "Snapshot lacks identity or metadata path")
    TheSim:GetPersistentString(record.world_file .. ".meta", function(ok, value)
      if failed then return end
      local valid, meta = false, nil
      if ok and value then valid, meta = RunInSandbox(value) end
      if not valid or type(meta) ~= "table" or type(meta.clock) ~= "table" then
        failed = true; finish(false, "Could not read native snapshot metadata"); return
      end
      result[i] = {snapshot_id = record.snapshot_id, day = (meta.clock.cycles or 0) + 1,
        phase = meta.clock.phase, season = meta.seasons and meta.seasons.season or nil, is_current = i == 1}
      pending = pending - 1
      if pending == 0 then done({world_id = worldid(), snapshots = result}) end
    end)
  end
end
`;

const programs = {
  ...provisionPrograms,
  status: 'finish(true, summary(true))',
  snapshots: 'snapshots(function(value) finish(true, value) end)',
  checkpoint: 'assert(TheWorld and TheWorld.ismastersim, "World is unavailable"); ShardGameIndex:SaveCurrent(function() snapshots(function(value) finish(true, value) end) end)',
  // The live master resolves relative counts and advances one extra slot in
  // the first 30s after a save. Call that handler in the same simulation tick
  // as enumeration. A separate c_reset() always requests count zero.
  rollback: `
assert(worldid() == q.world_id, "Rollback world identity changed")
assert(TheWorld and TheWorld.ismastershard, "Rollback requires the owning master shard")
local source = TheNet:ListSnapshots(worldid(), TheNet:IsOnlineMode(), 10)
local index
for i, record in ipairs(source or {}) do
    if record.snapshot_id == q.snapshot_id then index = i; break end
end
assert(index, "Selected checkpoint no longer exists")
local count = 0
if index > 1 then
    local autosaver = TheWorld.net and TheWorld.net.components.autosaver
    local recent = not autosaver or GetTime() - autosaver:GetLastSaveTime() < 30
    count = recent and index - 1 or index
end
assert(type(WorldRollbackFromSim) == "function", "Native world rollback handler is unavailable")
TheWorld:PushEvent("ms_setautosaveenabled", false)
finish(true, {state = "restarting", world_id = q.world_id, snapshot_id = q.snapshot_id, rollback_count = count})
WorldRollbackFromSim(count)
`,
  trial_prepare: `
assert(not rawget(_G, "_DST_MCP_TRIAL"), "Trial has already been prepared")
local p = player()
assert(TheWorld.state.phase == "day", "Prepare the baseline in daylight")
settings()
local wprefab = q.weapon or "axe"
local aprefab = q.armor or "armorwood"
local weapon = SpawnPrefab(wprefab)
local armor = SpawnPrefab(aprefab)
assert(weapon and armor, "Could not create ordinary trial equipment")
p.components.inventory:GiveItem(weapon)
p.components.inventory:Equip(weapon)
p.components.inventory:GiveItem(armor)
p.components.inventory:Equip(armor)
rawset(_G, "_DST_MCP_TRIAL", {run_id = q.run_id})
local value = summary(); value.loadout = {wprefab, aprefab}; finish(true, value)
`,
  trial_place_arena: `
assert(not rawget(_G, "_DST_MCP_TRIAL"), "Arena placement requires a new, unprepared trial world")
local p = player()
assert(TheWorld.state.phase == "day", "Choose the arena in daylight")
local px, _, pz = p.Transform:GetWorldPosition()
local flags = {ignorewalls = false, ignorecreep = true, allowocean = false}
local function suitable(x, z)
  if not TheWorld.Map:IsPassableAtPoint(x, 0, z) then return false end
  for _, approach in ipairs({{0, 24}, {90, 28}, {180, 32}, {270, 26}, {45, 30}}) do
    local angle = approach[1] * math.pi / 180
    local tx, tz = x + math.cos(angle) * approach[2], z + math.sin(angle) * approach[2]
    if not TheWorld.Map:IsPassableAtPoint(tx, 0, tz)
      or not TheWorld.Pathfinder:IsClear(x, 0, z, tx, 0, tz, flags) then return false end
  end
  for _, entity in ipairs(TheSim:FindEntities(x, 0, z, 86)) do
    if entity ~= p and not entity:HasTag("isdead")
      and (entity.prefab == "beefalo" or entity.prefab == "tallbird" or entity.prefab == "lightninggoat" or entity.prefab == "otter"
        or entity.prefab == "beehive" or entity.prefab == "wasphive"
        or entity.prefab == "bee" or entity.prefab == "killerbee"
        or entity.prefab == "pond" or entity.prefab == "pond_mos" or entity.prefab == "frog"
        or entity.prefab == "spiderden" or entity.prefab == "spiderden_2" or entity.prefab == "spiderden_3"
        or entity:HasTag("hive") or entity:HasTag("monster") or entity:HasTag("hostile")) then return false end
  end
  return true
end
for radius = 32, 768, 32 do
  for bearing = 0, 15 do
    local angle = bearing * math.pi / 8
    local x, z = px + math.cos(angle) * radius, pz + math.sin(angle) * radius
    if suitable(x, z) then
      p.Physics:Teleport(x, 0, z)
      finish(true, {world_id = worldid(), x = x, z = z})
      return
    end
  end
end
error("No dry arena with clear approaches and 86 units of creature isolation was found")
`,
  trial_resume: `
local p = player()
settings()
local state = rawget(_G, "_DST_MCP_TRIAL")
assert(not state or state.run_id == q.run_id, "Different trial already armed")
state = state or {run_id = q.run_id}
rawset(_G, "_DST_MCP_TRIAL", state)
assert(not state.round, "Previous round remains; restore the baseline before retrying")
finish(true, summary())
`,
  trial_interactive_reset: `
assert(TheWorld and TheWorld.ismastersim, "Owning master world is unavailable")
assert(#AllPlayers == 1, "Exactly one connected survivor is required")
local p = AllPlayers[1]
assert(p.prefab == "wilson", "Wilson is required for interactive trials")
settings()
local state = rawget(_G, "_DST_MCP_TRIAL")
assert(not state or state.run_id == q.run_id, "Different trial already armed")
state = state or {run_id = q.run_id}
rawset(_G, "_DST_MCP_TRIAL", state)
if state.round then
  local round = state.round
  round.ended = true
  if round.herd_monitor then round.herd_monitor:Cancel() end
  if round.shadow_monitor then round.shadow_monitor:Cancel() end
  if round.charge_monitor then round.charge_monitor:Cancel() end
  if round.passage_monitor then round.passage_monitor:Cancel() end
  if round.comparison_cooldown then round.comparison_cooldown:Cancel() end
  if round.restore_population then round.restore_population() end
  if round.onaxehit then p:RemoveEventCallback("onhitother", round.onaxehit) end
  if round.onreserveequip then p:RemoveEventCallback("equip", round.onreserveequip) end
  if round.comparison_equip then p:RemoveEventCallback("equip", round.comparison_equip) end
  if round.onattackother then p:RemoveEventCallback("onattackother", round.onattackother) end
  if round.onbuilditem then p:RemoveEventCallback("builditem", round.onbuilditem) end
  if round.onweaponswap then p:RemoveEventCallback("equip", round.onweaponswap) end
  if round.onitemget then p:RemoveEventCallback("itemget", round.onitemget) end
  if round.onhit then p:RemoveEventCallback("attacked", round.onhit) end
  if round.ondeath then p:RemoveEventCallback("death", round.ondeath) end
  if round.onhealth then p:RemoveEventCallback("healthdelta", round.onhealth) end
  for _, ent in ipairs(round.spawned or {}) do
    if ent and ent:IsValid() then ent:Remove() end
  end
  state.round = nil
end
state.passage_kit = nil
local px, _, pz = p.Transform:GetWorldPosition()
local ax, az = q.x or px, q.z or pz
local sweep_prefabs = {
  beefalo = true, tallbird = true, tallbirdnest = true, lightninggoat = true, otter = true,
  pigman = true, pighouse = true, bunnyman = true, frog = true, bee = true, killerbee = true,
  spider = true, spider_warrior = true, spider_hider = true, spider_spitter = true, spider_dropper = true,
  spiderden = true, spiderden_2 = true, spiderden_3 = true, dropperweb = true,
  hound = true, firehound = true, icehound = true, houndfire = true, fire = true, campfire = true,
  wall_stone = true, worm = true, monkey = true, slurtle = true, snurtle = true, slurper = true,
  bat = true, merm = true, crawlinghorror = true, terrorbeak = true,
  knight = true, bishop = true, rook = true, knight_nightmare = true, bishop_nightmare = true, rook_nightmare = true,
}
local removed = 0
for _, ent in ipairs(TheSim:FindEntities(ax, 0, az, 90)) do
  if ent and ent:IsValid() and ent ~= p and not ent:HasTag("player") and not ent:HasTag("INLIMBO") then
    if sweep_prefabs[ent.prefab] or ent:HasTag("monster") or ent:HasTag("hostile")
      or ent:HasTag("shadowcreature") or ent:HasTag("chess") or ent:HasTag("_inventoryitem") then
      ent:Remove()
      removed = removed + 1
    end
  end
end
local wprefab = q.weapon or "axe"
local aprefab = q.armor or "armorwood"
local revived = false
if p:HasTag("playerghost") or (p.components.health and p.components.health:IsDead()) then
  p:PushEvent("respawnfromghost")
  revived = true
else
  local inv = p.components.inventory
  if inv then
    local active = inv:GetActiveItem()
    if active and active:IsValid() then inv:SetActiveItem(nil); active:Remove() end
    for _, slot in ipairs({EQUIPSLOTS.HANDS, EQUIPSLOTS.BODY, EQUIPSLOTS.HEAD}) do
      local eq = inv:GetEquippedItem(slot)
      if eq and eq:IsValid() then inv:Unequip(slot); eq:Remove() end
    end
    local main_items = {}
    for slot, item in pairs(inv.itemslots or {}) do main_items[#main_items + 1] = {slot, item} end
    for _, pair in ipairs(main_items) do
      if pair[2] and pair[2]:IsValid() then inv:RemoveItemBySlot(pair[1]); pair[2]:Remove() end
    end
    local ov = inv:GetOverflowContainer()
    if ov and ov.slots then
      local ov_items = {}
      for slot, item in pairs(ov.slots) do ov_items[#ov_items + 1] = {slot, item} end
      for _, pair in ipairs(ov_items) do
        if pair[2] and pair[2]:IsValid() then ov:RemoveItemBySlot(pair[1]); pair[2]:Remove() end
      end
    end
    local weapon = assert(SpawnPrefab(wprefab), "Could not create ordinary trial weapon")
    local armor = assert(SpawnPrefab(aprefab), "Could not create ordinary trial armor")
    inv:GiveItem(weapon); inv:Equip(weapon)
    inv:GiveItem(armor); inv:Equip(armor)
  end
  if p.components.combat then p.components.combat:SetTarget(nil); p.components.combat:DropTarget() end
  if p.components.freezable then p.components.freezable:Unfreeze() end
  if p.components.burnable and p.components.burnable:IsBurning() then p.components.burnable:Extinguish() end
  if p.components.health then
    if p.components.health.SetPenalty then p.components.health:SetPenalty(0) end
    p.components.health:SetPercent(1)
  end
  if p.components.hunger then p.components.hunger:SetPercent(1) end
  if p.components.sanity then p.components.sanity:SetPercent(1) end
  if p.components.temperature then p.components.temperature:SetTemperature(25) end
  if p.components.moisture then
    if p.components.moisture.SetPercent then p.components.moisture:SetPercent(0)
    elseif p.components.moisture.DoDelta then p.components.moisture:DoDelta(-100) end
  end
  p.Physics:Stop()
  p.Physics:Teleport(ax, 0, az)
  if p.sg then p.sg:GoToState("idle") end
end
TheWorld:PushEvent("ms_setphase", "day")
local value = summary(true)
value.revived = revived
value.removed = removed
value.x = ax
value.z = az
value.loadout = {wprefab, aprefab}
finish(true, value)
`,
  trial_passage_kit: `
local state, p = trial(), player()
assert(not state.round and not state.passage_kit, "Restore baseline before preparing the passage kit")
assert(TheWorld.state.phase == "day", "Passage kit must start in daylight")
for _, supply in ipairs({{"carrot", 7}, {"torch", 1}, {"twigs", 2}, {"cutgrass", 2}}) do
  local item = assert(SpawnPrefab(supply[1]), "Could not create ordinary passage supplies")
  if supply[2] > 1 then item.components.stackable:SetStackSize(supply[2]) end
  p.components.inventory:GiveItem(item)
end
if q.scenario:sub(1, 10) == "nightmare_" then
  local inv = p.components.inventory
  local axe = assert(inv:GetEquippedItem(EQUIPSLOTS.HANDS), "Prepared axe is missing")
  assert(axe.prefab == "axe", "Unexpected hands before lantern setup")
  local lantern = assert(SpawnPrefab("lantern"), "Could not create ordinary passage light")
  inv:GiveItem(lantern)
  inv:Equip(lantern)
  axe:Remove()
  TheWorld:PushEvent("ms_setphase", "night")
end
state.passage_kit = q.scenario
finish(true, {scenario = q.scenario})
`,
  trial_spawn: `
local state, p = trial(), player()
assert(not state.round, "Restore baseline before spawning another round")
local pair = q.scenario == "beefalo_pair" or q.scenario == "beefalo_pair_dusk"
local dusk = q.scenario == "beefalo_pair_dusk"
local night_kit = q.scenario == "tallbird_night" or q.scenario == "lightninggoat_night" or q.scenario == "lightninggoat_charged_night"
local nightmare_passage = q.scenario:sub(1, 10) == "nightmare_"
local single_nightmare = nightmare_passage and #q.prefabs == 1
local passage = q.scenario == "frog_pin" or q.scenario == "hound_lunge" or nightmare_passage
assert(not passage or state.passage_kit == q.scenario, "Confirm the matching passage kit before spawning threats")
assert(TheWorld.state.phase == (nightmare_passage and "night" or "day"), "Unexpected fixture start light phase")
local shadows = q.prefabs[1] == "crawlinghorror" or q.prefabs[1] == "terrorbeak"
local evade = q.scenario == "evade_ruins"
local clockworks = not evade and (q.prefabs[1] == "knight" or q.prefabs[1] == "bishop" or q.prefabs[1] == "rook")
local px, py, pz = p.Transform:GetWorldPosition()
local angle = q.bearing * math.pi / 180
local cx, cz = px + math.cos(angle) * q.distance, pz + math.sin(angle) * q.distance
for _, entity in ipairs(TheSim:FindEntities((px + cx) / 2, 0, (pz + cz) / 2, (pair or q.scenario == "beefalo" or q.scenario == "beefalo_meat_hunt") and 70 or 35)) do
  local interfering = entity.prefab == "beefalo" or entity.prefab == "tallbird" or entity.prefab == "lightninggoat" or entity.prefab == "otter" or entity:HasTag("monster") or entity:HasTag("hostile")
  if shadows and entity:HasTag("shadowcreature") or clockworks and entity:HasTag("chess") then interfering = true end
  if q.scenario == "frankenpig_house" and (entity.prefab == "pighouse" or entity.prefab == "pigman") then interfering = true end
  assert(entity == p or not interfering or entity:HasTag("isdead"), "Existing nearby creature would contaminate this isolated fixture")
end
local positions = {}
local fx, fz = math.cos(angle), math.sin(angle)
local function fixturepoint(forward, side)
  return px + fx * forward - fz * side, pz + fz * forward + fx * side
end
for i, prefab in ipairs(q.prefabs) do
  local offset = not pair and (i - (#q.prefabs + 1) / 2) * 2.5 or 0
  local back = pair and (i - 1) * 12 or 0
  if q.scenario == "clockwork_trio" and prefab == "rook" then offset, back = 0, 6 end
  local x, z = cx + math.cos(angle) * back - math.sin(angle) * offset, cz + math.sin(angle) * back + math.cos(angle) * offset
  if passage then
    local approach = q.scenario == "frog_pin" and 1.8 or prefab == "hound" and 3 or single_nightmare and 1.35 or 6
    x, z = fixturepoint(approach, offset * (q.scenario == "frog_pin" and 0.38 or 1))
  end
  assert(TheWorld.Map:IsPassableAtPoint(x, 0, z), "Fixture position is not passable land")
  assert(TheWorld.Pathfinder:IsClear(px, 0, pz, x, 0, z, {ignorewalls = false, ignorecreep = true, allowocean = false}), "Fixture approach is obstructed")
  positions[i] = {x = x, z = z, prefab = prefab}
end
if passage then
  assert(TheWorld.Map:IsPassableAtPoint(cx, 0, cz), "Passage waypoint is not passable land")
  if q.scenario == "frog_pin" then
    local wall_points = {}
    for side = -2, 2 do
      local x, z = fixturepoint(-1.7, side)
      assert(TheWorld.Map:IsPassableAtPoint(x, 0, z), "Frog pocket wall is off land")
      wall_points[#wall_points + 1] = {x = x, z = z}
    end
    for _, side in ipairs({-1.7, 1.7}) do
      for forward = -1, 3 do
        local x, z = fixturepoint(forward, side)
        assert(TheWorld.Map:IsPassableAtPoint(x, 0, z), "Frog pocket side wall is off land")
        wall_points[#wall_points + 1] = {x = x, z = z}
      end
    end
    for _, point in ipairs(wall_points) do
      local wall = assert(SpawnPrefab("wall_stone"), "Could not create native pocket wall")
      wall.Transform:SetPosition(point.x, 0, point.z)
    end
  end
end
if dusk then
  local clock = assert(TheWorld.net and TheWorld.net.components.clock, "Native master clock unavailable")
  local firex, firez = px - math.sin(angle) * 4, pz + math.cos(angle) * 4
  assert(TheWorld.Map:IsPassableAtPoint(firex, 0, firez), "Campfire requires passable land")
  local fire = assert(SpawnPrefab("campfire"), "Could not create natural campfire")
  fire.Transform:SetPosition(firex, 0, firez)
  fire.components.fueled:SetPercent(1)
  assert(fire.components.burnable:IsBurning(), "Fixture campfire did not light")
  for _, prefab in ipairs({"torch", "twigs", "cutgrass"}) do
    local item = assert(SpawnPrefab(prefab), "Could not create night supplies")
    if prefab ~= "torch" then item.components.stackable:SetStackSize(2) end
    p.components.inventory:GiveItem(item)
  end
  TheWorld:PushEvent("ms_setphase", "dusk")
  local remaining = clock:GetTimeUntilPhase("night")
  assert(remaining >= 9, "World does not have the required dusk phase")
  clock:LongUpdate(remaining - 9)
end
if night_kit or q.scenario == "worm_wave" then
  for _, prefab in ipairs({"torch", "lantern"}) do
    local item = assert(SpawnPrefab(prefab), "Could not create light supply: " .. prefab)
    if item.components.fueled then item.components.fueled:SetPercent(1) end
    p.components.inventory:GiveItem(item)
  end
  if q.scenario == "lightninggoat_charged_night" then
    local inv = p.components.inventory
    local cur_head = inv:GetEquippedItem(EQUIPSLOTS.HEAD)
    if cur_head and cur_head:IsValid() then inv:Unequip(EQUIPSLOTS.HEAD); cur_head:Remove() end
    local hat = assert(SpawnPrefab("eyebrellahat"), "Could not create insulated eyebrella")
    if hat.components.fueled then hat.components.fueled:SetPercent(1) end
    inv:GiveItem(hat)
    inv:Equip(hat)
  end
  if night_kit then TheWorld:PushEvent("ms_setphase", "night") end
end
if q.scenario == "marotter" then
  local meat = assert(SpawnPrefab("meat"), "Could not create Marotter trial meat")
  if meat.components.stackable then meat.components.stackable:SetStackSize(2) end
  p.components.inventory:GiveItem(meat)
end
local round = {id = q.round_id, scenario = q.scenario, hits = 0, damage = 0, healing = 0, kills = 0, player_kills = 0, entities = {}, spawned = {}, started = GetTime(), player_dead = false}
state.round = round
local function event(kind, data)
  data = data or {}; data.kind = kind; data.run_id = q.run_id; data.round_id = q.round_id; data.elapsed = GetTime() - round.started
  print("${TRIAL_MARKER}" .. json.encode_compliant(data))
end
local reserve_axe
local offense = {hits = 0, damage = 0, by_target = {}}
round.axe_offense = offense
local function weapon_condition(item)
  if not item:IsValid() then return {id = tostring(item.GUID), broken = true, prefab = item.prefab} end
  return {id = tostring(item.GUID), prefab = item.prefab,
    uses = item.components.finiteuses and item.components.finiteuses:GetUses() or nil,
    freshness = item.components.perishable and item.components.perishable:GetPercent() or nil}
end
if q.weapon and not q.comparison_weapon then
  local inv = p.components.inventory
  local cur_hand = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
  if not cur_hand or cur_hand.prefab ~= q.weapon then
    local replacement = assert(SpawnPrefab(q.weapon), "Could not create requested trial weapon")
    inv:GiveItem(replacement)
    inv:Equip(replacement)
    if cur_hand and cur_hand:IsValid() then cur_hand:Remove() end
  end
end
if q.armor then
  local inv = p.components.inventory
  local cur_body = inv:GetEquippedItem(EQUIPSLOTS.BODY)
  local cur_head = inv:GetEquippedItem(EQUIPSLOTS.HEAD)
  if q.armor == "footballhat" then
    if cur_body and cur_body.prefab == "armorwood" then inv:Unequip(EQUIPSLOTS.BODY); cur_body:Remove() end
    if not cur_head or cur_head.prefab ~= "footballhat" then
      local hat = assert(SpawnPrefab("footballhat"), "Could not create requested football helmet")
      inv:GiveItem(hat)
      inv:Equip(hat)
    end
  elseif q.armor == "armorwood" then
    if cur_head and cur_head.prefab == "footballhat" then inv:Unequip(EQUIPSLOTS.HEAD); cur_head:Remove() end
    if not cur_body or cur_body.prefab ~= "armorwood" then
      local suit = assert(SpawnPrefab("armorwood"), "Could not create requested log suit")
      inv:GiveItem(suit)
      inv:Equip(suit)
    end
  end
end
if q.scenario == "low_armor_craft" or q.scenario == "low_dur_weapon" or q.scenario == "long_wave_gauntlet" then
  local inv = p.components.inventory
  local builder = p.components.builder
  local function give_stack(prefab, amount)
    local item = assert(SpawnPrefab(prefab), "Could not create trial craft material: " .. prefab)
    if amount > 1 and item.components.stackable then item.components.stackable:SetStackSize(amount) end
    inv:GiveItem(item)
  end
  if builder and builder.UnlockRecipe then
    for _, rec in ipairs({"rope", "footballhat", "armorwood", "armorgrass", "spear", "axe", "pickaxe"}) do
      if AllRecipes[rec] then builder:UnlockRecipe(rec) end
    end
  end
  round.crafts = {}
  round.onbuilditem = function(_, data)
    if round.ended or not data then return end
    local name = (data.recipe and data.recipe.name) or (data.item and data.item.prefab) or "unknown"
    round.crafts[name] = (round.crafts[name] or 0) + 1
    event("trial_craft", {recipe = name, count = round.crafts[name]})
  end
  p:ListenForEvent("builditem", round.onbuilditem)
  if q.scenario == "low_armor_craft" then
    local target_arm = inv:GetEquippedItem(q.armor == "footballhat" and EQUIPSLOTS.HEAD or EQUIPSLOTS.BODY)
    if target_arm and target_arm.components.armor then target_arm.components.armor:SetPercent(0.12) end
    give_stack("log", 8)
    give_stack("rope", 2)
    give_stack("pigskin", 1)
    give_stack("cutgrass", 6)
    give_stack("twigs", 4)
  elseif q.scenario == "low_dur_weapon" then
    local cur_hand = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
    local worn_pick = assert(SpawnPrefab("pickaxe"), "Could not create worn pickaxe")
    if worn_pick.components.finiteuses then worn_pick.components.finiteuses:SetUses(3) end
    inv:GiveItem(worn_pick)
    inv:Equip(worn_pick)
    if cur_hand and cur_hand:IsValid() then cur_hand:Remove() end
    give_stack("twigs", 4)
    give_stack("flint", 4)
    give_stack("rope", 2)
    give_stack("cutgrass", 6)
    round.weapon_swaps = {}
    round.onweaponswap = function(_, data)
      if round.ended or not data or data.eslot ~= EQUIPSLOTS.HANDS or not data.item then return end
      local pr = data.item.prefab
      if data.item == worn_pick or pr == "torch" or pr == "lantern" then return end
      round.weapon_swaps[#round.weapon_swaps + 1] = {prefab = pr, elapsed = GetTime() - round.started}
      event("trial_weapon_swap", {prefab = pr})
    end
    p:ListenForEvent("equip", round.onweaponswap)
  elseif q.scenario == "long_wave_gauntlet" then
    local target_arm = inv:GetEquippedItem(q.armor == "footballhat" and EQUIPSLOTS.HEAD or EQUIPSLOTS.BODY)
    if target_arm and target_arm.components.armor then target_arm.components.armor:SetPercent(0.40) end
    give_stack("log", 8)
    give_stack("rope", 2)
    give_stack("pigskin", 1)
    give_stack("twigs", 4)
    give_stack("cutgrass", 6)
    give_stack("flint", 2)
  end
end
if q.scenario == "beefalo_meat_hunt" then
  local function count_hunt_items()
    local inv = p.components.inventory
    local totals = {meat = 0, pigskin = 0, beefalowool = 0, horn = 0}
    local function add_item(item)
      if not item or not item:IsValid() then return end
      if totals[item.prefab] ~= nil then
        totals[item.prefab] = totals[item.prefab] + (item.components.stackable and item.components.stackable:StackSize() or 1)
      end
    end
    for _, item in pairs(inv.itemslots or {}) do add_item(item) end
    local ov = inv:GetOverflowContainer()
    if ov and ov.slots then
      for _, item in pairs(ov.slots) do add_item(item) end
    end
    add_item(inv:GetActiveItem())
    return totals
  end
  round.loot_hunt = {dropped = {}, collected = {}, baseline = count_hunt_items()}
  round.sample_loot_hunt = function()
    local cur = count_hunt_items()
    for pr, now_n in pairs(cur) do
      local gain = now_n - (round.loot_hunt.baseline[pr] or 0)
      if gain > (round.loot_hunt.collected[pr] or 0) then
        round.loot_hunt.collected[pr] = gain
        event("trial_loot_collected", {prefab = pr, total = gain})
      end
    end
  end
  local tracked_stacks = {}
  round.onitemget = function(_, data)
    if round.ended or not data or not data.item then return end
    local it = data.item
    if it.components and it.components.stackable and not tracked_stacks[it]
      and (it.prefab == "meat" or it.prefab == "pigskin" or it.prefab == "beefalowool" or it.prefab == "horn") then
      tracked_stacks[it] = true
      it:ListenForEvent("stacksizechange", function()
        if not round.ended then round.sample_loot_hunt() end
      end)
    end
    round.sample_loot_hunt()
  end
  p:ListenForEvent("itemget", round.onitemget)
end
if q.comparison_weapon then
  local inv = p.components.inventory
  local first = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
  if q.comparison_weapon ~= "axe" then
    first = assert(SpawnPrefab(q.comparison_weapon), "Could not supply comparison weapon")
    inv:GiveItem(first)
    inv:Equip(first)
  end
  assert(first and first.prefab == q.comparison_weapon, "Comparison weapon was not equipped")
  local second = assert(SpawnPrefab(q.comparison_weapon), "Could not supply identical comparison spare")
  inv:GiveItem(second)
  assert(inv:GetItemSlot(second), "Comparison spare must be stowed")
  round.comparison = {hands = {first, second}, starting = {weapon_condition(first), weapon_condition(second)},
    offense = {hits = 0, damage = 0}}
  round.comparison.equipment = function() return {weapon_condition(first), weapon_condition(second)} end
  round.comparison_equip = function(_, data)
    if not round.ended and (data.item == first or data.item == second) then
      event("comparison_equipped", {item = weapon_condition(data.item)})
    end
  end
  p:ListenForEvent("equip", round.comparison_equip)
  local combat = assert(p.components.combat, "Native combat cooldown is unavailable")
  local prior_cooldown, prior_start, prior_period = false, nil, nil
  round.comparison_cooldown = p:DoPeriodicTask(FRAMES, function()
    if round.ended or round.player_dead then return end
    local cooling = combat:InCooldown()
    local started = combat.laststartattacktime
    if prior_cooldown and not cooling then
      event("wilson_cooldown_released", {attack_started = prior_start - round.started,
        expected_release = prior_start + prior_period - round.started})
    end
    if started and started ~= prior_start then
      event("wilson_native_attack_started", {attack_started = started - round.started,
        expected_release = started + combat.min_attack_period - round.started})
    end
    prior_cooldown, prior_start, prior_period = cooling, started, combat.min_attack_period
  end)
end
round.onaxehit = function(_, data)
  if round.ended or not data or data.from_doattack ~= true or data.redirected
    or (data.damageresolved or 0) <= 0 then return end
  if round.combat_finished and GetTime() > round.combat_finished then return end
  local id = data.target and tostring(data.target.GUID)
  local target = id and offense.by_target[id]
  if not target then return end
  local hand = passage and p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
  if hand and hand.prefab == "lantern" then
    event("wilson_lantern_hit", {target_id = id, prefab = target.prefab, damage = data.damageresolved,
      item_id = tostring(hand.GUID), registered_weapon = data.weapon and data.weapon.prefab or nil})
  end
  if round.comparison and data.weapon and data.weapon.prefab == q.comparison_weapon then
    local measured = round.comparison.offense
    measured.hits, measured.damage = measured.hits + 1, measured.damage + data.damageresolved
    event("wilson_weapon_hit", {target_id = id, prefab = target.prefab, damage = data.damageresolved,
      weapon_id = tostring(data.weapon.GUID), weapon = data.weapon.prefab})
  end
  if not data.weapon or data.weapon.prefab ~= "axe" then return end
  local elapsed = GetTime() - round.started
  target.hits, target.damage = target.hits + 1, target.damage + data.damageresolved
  target.first_hit, target.last_hit = target.first_hit or elapsed, elapsed
  offense.hits, offense.damage = offense.hits + 1, offense.damage + data.damageresolved
  if data.weapon == reserve_axe then round.clockwork.reserve_axe.hits = round.clockwork.reserve_axe.hits + 1 end
  event("wilson_axe_hit", {target_id = id, prefab = target.prefab, damage = data.damageresolved})
end
p:ListenForEvent("onhitother", round.onaxehit)
local shadow_mobs = {}
local clockwork_mobs, fixture_rooks = {}, {}
if clockworks then
  round.clockwork = {rook_hits = 0, rook_damage = 0, rook_kills = 0, hits_on_wilson = {}}
  if #positions == 3 then
    local inventory = p.components.inventory
    local hand = inventory:GetEquippedItem(EQUIPSLOTS.HANDS)
    assert(hand and hand.prefab == "axe" and #inventory:FindItems(function(item) return item.prefab == "axe" end) == 1,
      "Clockwork trio requires a single ordinary axe on the prepared baseline")
    reserve_axe = assert(SpawnPrefab("axe"), "Could not create the trio's reserve axe")
    inventory:GiveItem(reserve_axe)
    assert(inventory:GetItemSlot(reserve_axe) and inventory:GetEquippedItem(EQUIPSLOTS.HANDS) == hand, "Reserve axe must be stowed")
    local reserve = {starting_uses = reserve_axe.components.finiteuses:GetUses(), hits = 0}
    round.clockwork.reserve_axe = reserve
    round.onreserveequip = function(_, data)
      if not round.ended and not reserve.equipped_at and data.item == reserve_axe then
        reserve.equipped_at = GetTime() - round.started
        event("reserve_axe_equipped", {elapsed = reserve.equipped_at})
      end
    end
    p:ListenForEvent("equip", round.onreserveequip)
  end
end
if shadows then
  local sanity = assert(p.components.sanity, "Wilson needs native sanity for this fixture")
  assert(sanity:IsInsanityMode() and not sanity.inducedinsanity and not sanity.inducedlunacy, "Trial requires natural sanity")
  local original_population = TUNING.SANITYMONSTERS_MAXPOP
  TUNING.SANITYMONSTERS_MAXPOP = {0, 0}
  round.restore_population = function() TUNING.SANITYMONSTERS_MAXPOP = original_population end
  sanity:SetPercent(0)
  assert(sanity.current == 0 and sanity:IsInsane(), "Trial failed to reach zero sanity")
  local outsiders = {}
  local evidence = {initial_sanity = sanity.current, removed_alive = 0, extra_shadows = 0}
  round.shadow = evidence
  round.sample_shadows = function()
    local x, y, z = p.Transform:GetWorldPosition()
    for _, mob in ipairs(TheSim:FindEntities(x, y, z, 40, {"shadowcreature"}, {"INLIMBO", "isdead"})) do
      if (mob.prefab == "terrorbeak" or mob.prefab == "crawlinghorror") and not shadow_mobs[mob] and not outsiders[mob] then
        outsiders[mob] = true; evidence.extra_shadows = evidence.extra_shadows + 1
        event("unexpected_shadow", {prefab = mob.prefab})
      end
    end
    evidence.sanity, evidence.insane, evidence.pursuing = sanity.current, sanity:IsInsane() == true, 0
    for mob in pairs(shadow_mobs) do
      if mob:IsValid() and not mob.components.health:IsDead() and mob.components.combat.target == p then
        evidence.pursuing = evidence.pursuing + 1
      end
    end
  end
end
round.onhit = function(_, data)
  if round.ended then return end
  round.hits = round.hits + 1
  round.damage = round.damage + (data and data.damageresolved or 0)
  local attacker = data and data.attacker
  if clockworks and clockwork_mobs[attacker] then
    local counts = round.clockwork.hits_on_wilson
    counts[attacker.prefab] = (counts[attacker.prefab] or 0) + 1
  end
  event("player_hit", {hits = round.hits, health = p.components.health.currenthealth, attacker = data and data.attacker and data.attacker.prefab or nil})
end
round.ondeath = function()
  round.player_dead = true
  round.combat_finished = round.combat_finished or GetTime()
  event("player_death")
end
round.onhealth = function(_, data)
  if not round.ended and data and data.amount and data.amount > 0 then
    round.healing = round.healing + data.amount; event("player_healed", {amount = data.amount})
  end
end
p:ListenForEvent("attacked", round.onhit)
p:ListenForEvent("death", round.ondeath)
p:ListenForEvent("healthdelta", round.onhealth)
local function trackloot(source, counts)
  source:ListenForEvent("loot_prefab_spawned", function(_, data)
    local loot = data.loot
    counts[loot.prefab] = (counts[loot.prefab] or 0) + (loot.components.stackable and loot.components.stackable:StackSize() or 1)
  end)
end
local pair_mobs, passage_mobs, evade_mobs = {}, {}, {}
for i, position in ipairs(positions) do
  local nest
  if position.prefab == "tallbird" then
    nest = SpawnPrefab("tallbirdnest")
    assert(nest, "Could not create tallbird nest")
    nest.Transform:SetPosition(position.x, 0, position.z)
    nest.components.childspawner:StopSpawning()
    round.spawned[#round.spawned + 1] = nest
  end
  local mob = SpawnPrefab(position.prefab)
  assert(mob, "Could not create trial creature")
  mob.Transform:SetPosition(position.x, 0, position.z)
  round.spawned[#round.spawned + 1] = mob
  if pair then pair_mobs[i] = mob end
  if evade then evade_mobs[#evade_mobs + 1] = mob end
  if q.scenario == "frankenpig_house" then
    local house = SpawnPrefab("pighouse")
    assert(house and house.components.spawner and mob.MakeFrankenPig, "Native event house or resident unavailable")
    house.Transform:SetPosition(position.x, 0, position.z)
    round.spawned[#round.spawned + 1] = house
    mob:MakeFrankenPig()
    house.components.spawner:TakeOwnership(mob)
    house.components.spawner:GoHome(mob)
    assert(mob.franken and house.franken and house.components.spawner:IsOccupied(), "Expected an occupied Frankenswine house")
    local hammer = assert(SpawnPrefab("hammer"), "Ordinary house trial hammer unavailable")
    if not q.weapon then
      local spear = assert(SpawnPrefab("spear"), "Ordinary house trial weapon unavailable")
      p.components.inventory:GiveItem(spear)
    end
    p.components.inventory:GiveItem(hammer)
    p.components.inventory:Equip(hammer)
    local evidence = {event_active = IsSpecialEventActive(SPECIAL_EVENTS.HALLOWED_NIGHTS), form = "frankenpig", hammer_hits = 0, house_loot = {}, resident_loot = {}}
    round.house = evidence
    trackloot(house, evidence.house_loot)
    trackloot(mob, evidence.resident_loot)
    house:ListenForEvent("worked", function(_, data)
      if data.worker == p then
        evidence.hammer_hits = evidence.hammer_hits + 1
        if data.workleft <= 0 then evidence.hammered_occupied = house.components.spawner:IsOccupied() end
      end
    end)
    house:ListenForEvent("onremove", function()
      evidence.released = evidence.hammered_occupied == true and mob:IsValid() and not mob:IsInLimbo()
      event("house_removed", {released = evidence.released, hammer_hits = evidence.hammer_hits})
    end)
  end
  if nest then
    nest.components.childspawner:TakeOwnership(mob)
    nest.components.childspawner:SetMaxChildren(1)
    nest.components.pickable:Regen()
  end
  local fixture_id = tostring(mob.GUID)
  round.entities[#round.entities + 1] = {id = fixture_id, prefab = mob.prefab}
  offense.by_target[fixture_id] = {prefab = mob.prefab, hits = 0, damage = 0}
  if clockworks then
    clockwork_mobs[mob] = true
    if mob.prefab == "rook" then table.insert(fixture_rooks, mob) end
    mob:ListenForEvent("attacked", function(target, data)
      if round.ended or not data or (data.damageresolved or 0) <= 0 then return end
      local attacker = data.attacker
      if attacker == p and not round.clockwork.first_wilson_hit then
        round.clockwork.first_wilson_hit = target.prefab
      elseif clockwork_mobs[attacker] and attacker ~= target and attacker.prefab == "rook" then
        round.clockwork.rook_hits = round.clockwork.rook_hits + 1
        round.clockwork.rook_damage = round.clockwork.rook_damage + data.damageresolved
        event("rook_collateral_hit", {prefab = target.prefab, damage = data.damageresolved})
      end
    end)
  end
  if shadows then
    shadow_mobs[mob] = true
    mob:ListenForEvent("onremove", function()
      if not round.ended and not mob.components.health:IsDead() then
        round.shadow.removed_alive = round.shadow.removed_alive + 1
        event("shadow_removed_alive", {prefab = mob.prefab})
      end
    end)
  end
  mob:ListenForEvent("death", function(_, data)
    round.kills = round.kills + 1
    if round.kills == #positions then round.combat_finished = round.combat_finished or GetTime() end
    local by_player = data and data.afflicter == p
    if by_player then round.player_kills = round.player_kills + 1 end
    local attacker = data and data.afflicter
    local by_rook = clockworks and clockwork_mobs[attacker] and attacker ~= mob and attacker.prefab == "rook"
    if by_rook then round.clockwork.rook_kills = round.clockwork.rook_kills + 1 end
    event("mob_death", {prefab = mob.prefab, target_id = tostring(mob.GUID), by_trial_player = by_player == true, by_fixture_rook = by_rook == true})
  end)
  if q.scenario == "werepig" and mob.components.werebeast then
    mob.components.werebeast:SetWere(300)
  end
  if q.scenario == "lightninggoat_charged_night" and mob.setcharged then
    mob:setcharged(true)
  end
  if (q.scenario == "monkey_nightmare" or q.scenario == "monkey_pack" or q.scenario == "evade_ruins") and mob.prefab == "monkey" then
    if mob.SetNightmareMonkey then mob:SetNightmareMonkey()
    elseif mob.PushEvent then mob:PushEvent("ms_forcenightmarestate", {duration = 300}) end
  end
  if q.scenario == "beefalo_meat_hunt" and round.loot_hunt then
    trackloot(mob, round.loot_hunt.dropped)
  end
  if q.scenario == "tallbird_engaged" or q.scenario == "evade_ruins" or q.scenario == "worm_wave"
    or q.scenario == "hound_wave" or q.scenario == "monkey_pack" or q.scenario == "monkey_nightmare"
    or q.scenario == "bunnyman" or q.scenario == "bunnyman_pair" or q.scenario == "bee_group"
    or q.scenario == "killerbee_swarm" or q.scenario == "cave_spiders" or q.scenario == "long_wave_gauntlet" then
    if mob.components.combat then mob.components.combat:SetTarget(p) end
  end
  if passage then
    passage_mobs[mob] = false
    if single_nightmare then
      mob.components.combat:RestartCooldown()
      mob.sg:GoToState("idle")
    end
    mob.components.combat:SetTarget(p)
  end
end
if passage then
  round.passage = {waypoint_x = cx, waypoint_z = cz, health_before = p.components.health.currenthealth}
  round.passage_monitor = p:DoPeriodicTask(0.1, function()
    if round.ended or round.player_dead then return end
    local x, _, z = p.Transform:GetWorldPosition()
    local rows = {}
    for mob in pairs(passage_mobs) do
      if mob:IsValid() and not mob.components.health:IsDead() then
        local mx, _, mz = mob.Transform:GetWorldPosition()
        local attacking = mob.sg and mob.sg:HasStateTag("attack") or false
        if passage_mobs[mob] ~= attacking then
          event("passage_attack_phase", {target_id = tostring(mob.GUID), prefab = mob.prefab, attacking = attacking,
            state = mob.sg and mob.sg.currentstate.name or nil, x = x, z = z, mob_x = mx, mob_z = mz})
          passage_mobs[mob] = attacking
        end
        rows[#rows + 1] = {target_id = tostring(mob.GUID), x = mx, z = mz, pursuing = mob.components.combat.target == p}
      end
    end
    local remaining = math.sqrt((cx - x)^2 + (cz - z)^2)
    if not round.passage.arrival_elapsed and remaining <= 1.1 then
      round.passage.arrival_elapsed = GetTime() - round.started
      event("passage_arrival", {x = x, z = z, remaining = remaining, health = p.components.health.currenthealth})
    end
    round.passage.health = p.components.health.currenthealth
    event("passage_position", {x = x, z = z, targets = rows})
  end)
end
if #fixture_rooks > 0 and #positions > 1 then
  local charges = {samples = 0, closest_forward = {}}
  round.clockwork.charges = charges
  round.charge_monitor = p:DoPeriodicTask(0.1, function()
    if round.ended or round.player_dead then return end
    for _, rook in ipairs(fixture_rooks) do
      if rook:IsValid() and not rook.components.health:IsDead() and rook.sg:HasStateTag("running_collides") then
        charges.samples = charges.samples + 1
        local rx, _, rz = rook.Transform:GetWorldPosition()
        local heading = rook.Transform:GetRotation()
        for target in pairs(clockwork_mobs) do
          if target ~= rook and target:IsValid() and not target.components.health:IsDead() then
            local x, _, z = target.Transform:GetWorldPosition()
            local angle = DiffAngle(heading, rook:GetAngleToPoint(x, 0, z))
            if angle < 75 then
              local dist = math.sqrt((x - rx)^2 + (z - rz)^2)
              local key = tostring(rook.GUID) .. ":" .. tostring(target.GUID)
              local last = charges.closest_forward[key]
              if not last or dist < last.distance then
                local reach = rook.components.combat:GetHitRange() + target:GetPhysicsRadius(0)
                charges.closest_forward[key] = {rook = tostring(rook.GUID), target = tostring(target.GUID), prefab = target.prefab,
                  elapsed = GetTime() - round.started, rook_x = rx, rook_z = rz, target_x = x, target_z = z,
                  heading = heading, angle = angle, distance = dist, reach = reach, in_range = dist < reach,
                  rook_targeting_defender = rook.components.combat.target == target, defender_targeting_rook = target.components.combat.target == rook}
              end
            end
          end
        end
      end
    end
  end)
end
if shadows then
  round.sample_shadows()
  round.shadow_monitor = p:DoPeriodicTask(0.5, round.sample_shadows)
end
if pair then
  local a, b = pair_mobs[1], pair_mobs[2]
  a.components.herdmember:CreateHerd()
  local herd = a.components.herdmember:GetHerd()
  assert(herd and b.components.herdmember:GetHerd() == herd, "Beefalo did not join the same native herd")
  local proof = {same_herd = true, both_chased = false, split_seen = false, dusk_seen = false, night_seen = false,
    hits_after_split = 0, group_hits = 0, group_hits_after_split = 0}
  round.herd = proof
  local function chase()
    if round.ended or not a:IsValid() or not b:IsValid() or a.components.health:IsDead() or b.components.health:IsDead() then return 0 end
    local first, second = a.components.combat.target == p, b.components.combat.target == p
    if first and second then return 2 end
    if first or second then return 1, first and a or b end
    return 0
  end
  local function sample()
    local count, pursuer = chase()
    local phase = TheWorld.state.phase
    if count > 0 then
      if phase == "dusk" then proof.dusk_seen = true elseif phase == "night" then proof.night_seen = true end
    end
    if count == 2 and not proof.both_chased then
      proof.both_chased, proof.first_both_phase = true, phase
      event("herd_chase", {phase = phase})
    elseif count == 1 and proof.both_chased and not proof.split_seen then
      proof.split_seen, proof.first_split_elapsed = true, GetTime() - round.started
      event("herd_split", {pursuer = tostring(pursuer.GUID), phase = phase})
    end
    return count, pursuer
  end
  local pending
  round.onattackother = function(_, data)
    if data.target ~= a and data.target ~= b then return end
    local count, pursuer = sample()
    local other = data.target == a and b or a
    pending = {at = GetTime(), target = data.target, paired = count == 2, split = proof.split_seen,
      solo = count == 1 and pursuer == data.target, phase = TheWorld.state.phase,
      partner_distance = count == 1 and math.sqrt(data.target:GetDistanceSqToInst(other)) or nil}
  end
  p:ListenForEvent("onattackother", round.onattackother)
  for _, mob in ipairs(pair_mobs) do
    mob:ListenForEvent("newcombattarget", sample)
    mob:ListenForEvent("droppedtarget", sample)
    mob:ListenForEvent("attacked", function(target, data)
      if round.ended or data.attacker ~= p or not pending or pending.target ~= target
        or GetTime() - pending.at > FRAMES or (data.damageresolved or 0) <= 0 then return end
      if pending.paired then
        proof.group_hits = proof.group_hits + 1
        if pending.split then proof.group_hits_after_split = proof.group_hits_after_split + 1 end
      elseif pending.split and pending.solo then
        proof.hits_after_split = proof.hits_after_split + 1
        if not proof.first_split_hit_phase then
          proof.first_split_hit_phase, proof.first_split_hit_target = pending.phase, tostring(target.GUID)
          proof.first_split_hit_elapsed = GetTime() - round.started
          proof.first_split_hit_partner_distance = pending.partner_distance
          event("herd_split_hit", {target_id = proof.first_split_hit_target, phase = pending.phase})
        end
      end
      pending = nil
    end)
  end
  round.herd_monitor = p:DoPeriodicTask(0.25, sample)
end
if evade then
  local flee_dx, flee_dz = -fx, -fz
  local proof = {start_x = px, start_z = pz, flee_dx = flee_dx, flee_dz = flee_dz,
    final_x = px, final_z = pz, displacement = 0, projected_displacement = 0,
    pursuing = #evade_mobs, pursuing_within_22 = #evade_mobs, nearest_awake = 0,
    electrocuted_or_frozen = false}
  round.evade = proof
  round.sample_evade = function()
    local ex, _, ez = p.Transform:GetWorldPosition()
    local dx, dz = ex - px, ez - pz
    proof.final_x, proof.final_z = ex, ez
    proof.displacement = math.sqrt(dx * dx + dz * dz)
    proof.projected_displacement = dx * flee_dx + dz * flee_dz
    local pursuing, pursuing_22, nearest = 0, 0, math.huge
    for _, mob in ipairs(evade_mobs) do
      if mob:IsValid() and not mob.components.health:IsDead() then
        local asleep = (mob.components.sleeper and mob.components.sleeper:IsAsleep()) or mob:HasTag("sleeping")
        if not asleep then
          local mx, _, mz = mob.Transform:GetWorldPosition()
          local d = math.sqrt((mx - ex)^2 + (mz - ez)^2)
          if d < nearest then nearest = d end
          if mob.components.combat and mob.components.combat.target == p then
            pursuing = pursuing + 1
            if d <= 22.0 then pursuing_22 = pursuing_22 + 1 end
          end
        end
      end
    end
    proof.pursuing = pursuing
    proof.pursuing_within_22 = pursuing_22
    proof.nearest_awake = nearest < math.huge and nearest or nil
    proof.electrocuted_or_frozen = (p.sg and (p.sg:HasStateTag("electrocute") or p.sg:HasStateTag("frozen")))
      or p:HasTag("frozen") or p:HasTag("electrocute") or false
  end
  round.sample_evade()
end
event("fixture_ready", {scenario = q.scenario, targets = round.entities})
finish(true, {round_id = round.id, targets = round.entities, x = cx, z = cz})
`,
  trial_score: `
local state = trial()
local round = state.round
assert(round and round.id == q.round_id, "Round identity changed")
if round.sample_shadows then round.sample_shadows() end
if round.sample_evade then round.sample_evade() end
if round.sample_loot_hunt then round.sample_loot_hunt() end
local offense = round.axe_offense
offense.seconds = (round.combat_finished or GetTime()) - round.started
offense.damage_per_second = offense.seconds > 0 and offense.damage / offense.seconds or nil
local comparison = round.comparison
if comparison then
  local measured = comparison.offense
  measured.seconds = offense.seconds
  measured.damage_per_second = measured.seconds > 0 and measured.damage / measured.seconds or nil
end
finish(true, {round_id = round.id, scenario = round.scenario, axe_offense = offense, hits = round.hits, damage = round.damage, healing = round.healing,
 weapon_offense = comparison and comparison.offense or nil, starting_weapons = comparison and comparison.starting or nil,
 final_weapons = comparison and comparison.equipment() or nil,
 kills = round.kills, player_kills = round.player_kills, targets = round.entities, house = round.house, herd = round.herd, shadow = round.shadow, clockwork = round.clockwork, passage = round.passage, evade = round.evade, crafts = round.crafts, weapon_swaps = round.weapon_swaps, loot_hunt = round.loot_hunt, player_dead = round.player_dead, elapsed = GetTime() - round.started})
`,
  trial_end: `
local state = trial()
local round = state.round
assert(round and round.id == q.round_id, "Round identity changed")
round.ended = true
if round.herd_monitor then round.herd_monitor:Cancel() end
if round.shadow_monitor then round.shadow_monitor:Cancel() end
if round.charge_monitor then round.charge_monitor:Cancel() end
if round.passage_monitor then round.passage_monitor:Cancel() end
if round.comparison_cooldown then round.comparison_cooldown:Cancel() end
if round.restore_population then round.restore_population() end
if #AllPlayers == 1 then
  AllPlayers[1]:RemoveEventCallback("onhitother", round.onaxehit)
  if round.onreserveequip then AllPlayers[1]:RemoveEventCallback("equip", round.onreserveequip) end
  if round.comparison_equip then AllPlayers[1]:RemoveEventCallback("equip", round.comparison_equip) end
  if round.onattackother then AllPlayers[1]:RemoveEventCallback("onattackother", round.onattackother) end
  if round.onbuilditem then AllPlayers[1]:RemoveEventCallback("builditem", round.onbuilditem) end
  if round.onweaponswap then AllPlayers[1]:RemoveEventCallback("equip", round.onweaponswap) end
  if round.onitemget then AllPlayers[1]:RemoveEventCallback("itemget", round.onitemget) end
  AllPlayers[1]:RemoveEventCallback("attacked", round.onhit)
  AllPlayers[1]:RemoveEventCallback("death", round.ondeath)
  AllPlayers[1]:RemoveEventCallback("healthdelta", round.onhealth)
end
finish(true, {round_id = round.id, ended = true})
`,
};

export function operationLua(input, options = {}) {
  const q = validateOperation(input, options);
  const body = q.op === 'shutdown'
    ? `finish(true, {state = "stopping", save_requested = ${options.trial ? 'false' : 'true'}}); TheWorld:DoTaskInTime(0.1, function() c_shutdown(${options.trial ? 'false' : 'true'}) end)`
    : programs[q.op];
  const payload = JSON.stringify(q);
  // Validation restricts strings to identifiers/enums; still reject the literal delimiter.
  if (payload.includes(']=]')) throw new Error('Invalid console operation encoding.');
  return `local q=json.decode([=[${payload}]=]); local ops=rawget(_G,"_DST_MCP_OPS") or {}; rawset(_G,"_DST_MCP_OPS",ops); local old=ops[q.id]; if old then if old.value then print("${CONTROL_MARKER}"..json.encode_compliant(old.value)) end else ops[q.id]={}; local function finish(ok,value) local packet={id=q.id,ok=ok}; if ok then packet.result=value else packet.error=tostring(value):sub(1,450) end; ops[q.id].value=packet; print("${CONTROL_MARKER}"..json.encode_compliant(packet)) end; local ok,err=pcall(function() ${common}\n${body}\n end); if not ok then finish(false,err) end end`.replace(/\n/g, ' ');
}

// The native console truncates long lines and error output. Assemble only a
// validated server-owned program. No caller-supplied source enters this path.
export function operationConsoleRecords(request, options) {
  const source = operationLua(request, options);
  const { id, op } = request;
  if (Buffer.byteLength(source) <= 3800) return [{ id, source }];
  const parts = source.match(/.{1,1350}/g);
  const storage = '"_DST_MCP_PENDING_SOURCE"';
  const records = parts.map((part, index) => {
    const receipt = `${id}:chunk:${index + 1}`;
    const initialize = index === 0 ? `rawset(_G,${storage},{id="${id}",parts={}}); ` : '';
    return { id: receipt, source: initialize + `local s=rawget(_G,${storage}); local ok=s and s.id=="${id}" and #s.parts==${index}; if ok then s.parts[${index + 1}]=${JSON.stringify(part)} end; print("${CONTROL_MARKER}"..json.encode_compliant({id="${receipt}",ok=ok==true,error=not ok and "Incomplete console program" or nil}))` };
  });
  // Check both count and byte length before executing any fixture mutations.
  records.push({ id, source: `local s=rawget(_G,${storage}); rawset(_G,${storage},nil); local ok,err=pcall(function() assert(s and s.id=="${id}" and #s.parts==${parts.length},"Incomplete console program"); local text=table.concat(s.parts); assert(#text==${Buffer.byteLength(source)},"Truncated console program"); local fn,msg=loadstring(text,"=dst_mcp_${op}"); assert(fn,msg); fn() end); if not ok then print("${CONTROL_MARKER}"..json.encode_compliant({id="${id}",ok=false,error=tostring(err):sub(1,450)})) end` });
  return records;
}

export class ConsoleMessages {
  constructor(onControl, onTrial = () => {}) { this.buffer = ''; this.onControl = onControl; this.onTrial = onTrial; }
  push(chunk) {
    this.buffer += chunk.toString('utf8');
    if (this.buffer.length > 2_000_000) throw new Error('Server emitted an unterminated console message larger than 2 MB.');
    let end;
    while ((end = this.buffer.indexOf('\n')) >= 0) {
      const line = this.buffer.slice(0, end); this.buffer = this.buffer.slice(end + 1);
      for (const [marker, callback] of [[CONTROL_MARKER, this.onControl], [TRIAL_MARKER, this.onTrial]]) {
        const at = line.indexOf(marker);
        if (at < 0) continue;
        // Console echo contains the marker inside source text; only tagged JSON is data.
        const payload = line.slice(at + marker.length).trim();
        if (!payload.startsWith('{')) continue;
        let data;
        try { data = JSON.parse(payload); } catch (error) { throw new Error(`Malformed ${marker} response`, { cause: error }); }
        callback(data);
      }
    }
  }
}
