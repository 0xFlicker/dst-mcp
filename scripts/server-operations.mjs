// Fixed server-console operations for the owned local development server.
// This module never accepts Lua source from its caller.
export const CONTROL_MARKER = 'DST_MCP_CONTROL:';
export const TRIAL_MARKER = 'DST_MCP_TRIAL:';
export const scenarios = Object.freeze({
  spider: ['spider'],
  spiders: ['spider', 'spider', 'spider'],
  spider_warrior: ['spider', 'spider', 'spider_warrior'],
  tallbird: ['tallbird'],
  tallbird_engaged: ['tallbird'],
  beefalo: ['beefalo'],
  beefalo_pair: ['beefalo', 'beefalo'],
  beefalo_pair_dusk: ['beefalo', 'beefalo'],
  frankenpig_house: ['pigman'],
});

const idPattern = /^[A-Za-z0-9_-]{1,100}$/;
export function validateOperation(input, { trial = false } = {}) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Supply a typed server operation.');
  const q = { ...input };
  if (!idPattern.test(q.id ?? '')) throw new Error('Operation id must contain 1–100 letters, digits, underscores or dashes.');
  const fields = {
    status: [], snapshots: [], checkpoint: [], shutdown: [],
    rollback: ['world_id', 'snapshot_id'],
    trial_prepare: ['run_id'], trial_resume: ['run_id'],
    trial_spawn: ['run_id', 'round_id', 'scenario', 'distance', 'bearing'],
    trial_score: ['run_id', 'round_id'], trial_end: ['run_id', 'round_id'],
  }[q.op];
  if (!fields) throw new Error(`Unsupported server operation: ${q.op}`);
  for (const key of Object.keys(q)) if (!['id', 'op', ...fields].includes(key)) throw new Error(`Unexpected ${q.op} field: ${key}`);
  if (q.op.startsWith('trial_') && !trial) throw new Error('Fixture operations require a verified trial manifest.');
  if (q.op === 'rollback') {
    if (!idPattern.test(q.world_id ?? '') || !Number.isInteger(q.snapshot_id) || q.snapshot_id <= 0) throw new Error('Rollback requires an observed world_id and positive snapshot_id.');
  }
  if (q.op.startsWith('trial_') && !idPattern.test(q.run_id ?? '')) throw new Error('Trial run_id is required.');
  if (['trial_spawn', 'trial_score', 'trial_end'].includes(q.op) && !idPattern.test(q.round_id ?? '')) throw new Error('Trial round_id is required.');
  if (q.op === 'trial_spawn') {
    if (!Object.hasOwn(scenarios, q.scenario)) throw new Error('Unknown combat scenario.');
    if (!Number.isFinite(q.distance) || q.distance < 10 || q.distance > 24) throw new Error('Fixture distance must be within 10–24 units.');
    if (!Number.isFinite(q.bearing) || q.bearing < 0 || q.bearing >= 360) throw new Error('Fixture bearing must be within 0–359 degrees.');
    q.prefabs = scenarios[q.scenario];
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
local axe = SpawnPrefab("axe")
local armor = SpawnPrefab("armorwood")
assert(axe and armor, "Could not create ordinary trial equipment")
p.components.inventory:GiveItem(axe)
p.components.inventory:Equip(axe)
p.components.inventory:GiveItem(armor)
p.components.inventory:Equip(armor)
rawset(_G, "_DST_MCP_TRIAL", {run_id = q.run_id})
local value = summary(); value.loadout = {"axe", "armorwood"}; finish(true, value)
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
  trial_spawn: `
local state, p = trial(), player()
assert(not state.round, "Restore baseline before spawning another round")
assert(TheWorld.state.phase == "day", "Combat fixture requires daylight")
local pair = q.scenario == "beefalo_pair" or q.scenario == "beefalo_pair_dusk"
local dusk = q.scenario == "beefalo_pair_dusk"
local px, py, pz = p.Transform:GetWorldPosition()
local angle = q.bearing * math.pi / 180
local cx, cz = px + math.cos(angle) * q.distance, pz + math.sin(angle) * q.distance
for _, entity in ipairs(TheSim:FindEntities((px + cx) / 2, 0, (pz + cz) / 2, (pair or q.scenario == "beefalo") and 70 or 35)) do
  local interfering = entity.prefab == "beefalo" or entity.prefab == "tallbird" or entity:HasTag("monster") or entity:HasTag("hostile")
  if q.scenario == "frankenpig_house" and (entity.prefab == "pighouse" or entity.prefab == "pigman") then interfering = true end
  assert(entity == p or not interfering or entity:HasTag("isdead"), "Existing nearby creature would contaminate this isolated fixture")
end
local positions = {}
for i, prefab in ipairs(q.prefabs) do
  local offset = not pair and #q.prefabs > 1 and (i - 2) * 2.5 or 0
  local back = pair and (i - 1) * 12 or 0
  local x, z = cx + math.cos(angle) * back - math.sin(angle) * offset, cz + math.sin(angle) * back + math.cos(angle) * offset
  assert(TheWorld.Map:IsPassableAtPoint(x, 0, z), "Fixture position is not passable land")
  assert(TheWorld.Pathfinder:IsClear(px, 0, pz, x, 0, z, {ignorewalls = false, ignorecreep = true, allowocean = false}), "Fixture approach is obstructed")
  positions[i] = {x = x, z = z, prefab = prefab}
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
local round = {id = q.round_id, scenario = q.scenario, hits = 0, damage = 0, healing = 0, kills = 0, player_kills = 0, entities = {}, started = GetTime(), player_dead = false}
state.round = round
local function event(kind, data)
  data = data or {}; data.kind = kind; data.run_id = q.run_id; data.round_id = q.round_id; data.elapsed = GetTime() - round.started
  print("${TRIAL_MARKER}" .. json.encode_compliant(data))
end
round.onhit = function(_, data)
  if round.ended then return end
  round.hits = round.hits + 1
  round.damage = round.damage + (data and data.damageresolved or 0)
  event("player_hit", {hits = round.hits, health = p.components.health.currenthealth, attacker = data and data.attacker and data.attacker.prefab or nil})
end
round.ondeath = function() round.player_dead = true; event("player_death") end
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
local pair_mobs = {}
for i, position in ipairs(positions) do
  local nest
  if position.prefab == "tallbird" then
    nest = SpawnPrefab("tallbirdnest")
    assert(nest, "Could not create tallbird nest")
    nest.Transform:SetPosition(position.x, 0, position.z)
    nest.components.childspawner:StopSpawning()
  end
  local mob = SpawnPrefab(position.prefab)
  assert(mob, "Could not create trial creature")
  mob.Transform:SetPosition(position.x, 0, position.z)
  if pair then pair_mobs[i] = mob end
  if q.scenario == "frankenpig_house" then
    local house = SpawnPrefab("pighouse")
    assert(house and house.components.spawner and mob.MakeFrankenPig, "Native event house or resident unavailable")
    house.Transform:SetPosition(position.x, 0, position.z)
    mob:MakeFrankenPig()
    house.components.spawner:TakeOwnership(mob)
    house.components.spawner:GoHome(mob)
    assert(mob.franken and house.franken and house.components.spawner:IsOccupied(), "Expected an occupied Frankenswine house")
    local hammer, spear = SpawnPrefab("hammer"), SpawnPrefab("spear")
    assert(hammer and spear, "Ordinary house trial tools unavailable")
    p.components.inventory:GiveItem(spear)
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
  round.entities[#round.entities + 1] = {id = tostring(mob.GUID), prefab = mob.prefab}
  mob:ListenForEvent("death", function(_, data)
    round.kills = round.kills + 1
    local by_player = data and data.afflicter == p
    if by_player then round.player_kills = round.player_kills + 1 end
    event("mob_death", {prefab = mob.prefab, target_id = tostring(mob.GUID), by_trial_player = by_player == true})
  end)
  if q.scenario == "tallbird_engaged" then mob.components.combat:SetTarget(p) end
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
event("fixture_ready", {scenario = q.scenario, targets = round.entities})
finish(true, {round_id = round.id, targets = round.entities, x = cx, z = cz})
`,
  trial_score: `
local state = trial()
local round = state.round
assert(round and round.id == q.round_id, "Round identity changed")
finish(true, {round_id = round.id, scenario = round.scenario, hits = round.hits, damage = round.damage, healing = round.healing,
 kills = round.kills, player_kills = round.player_kills, targets = round.entities, house = round.house, herd = round.herd, player_dead = round.player_dead, elapsed = GetTime() - round.started})
`,
  trial_end: `
local state = trial()
local round = state.round
assert(round and round.id == q.round_id, "Round identity changed")
round.ended = true
if round.herd_monitor then round.herd_monitor:Cancel() end
if #AllPlayers == 1 then
  if round.onattackother then AllPlayers[1]:RemoveEventCallback("onattackother", round.onattackother) end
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
  return `local q=json.decode([=[${payload}]=]); local ops=rawget(_G,"_DST_MCP_OPS") or {}; rawset(_G,"_DST_MCP_OPS",ops); local old=ops[q.id]; if old then if old.value then print("${CONTROL_MARKER}"..json.encode_compliant(old.value)) end else ops[q.id]={}; local function finish(ok,value) local packet={id=q.id,ok=ok}; if ok then packet.result=value else packet.error=tostring(value) end; ops[q.id].value=packet; print("${CONTROL_MARKER}"..json.encode_compliant(packet)) end; local ok,err=xpcall(function() ${common}\n${body}\n end,debug.traceback); if not ok then finish(false,err) end end`.replace(/\n/g, ' ');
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
