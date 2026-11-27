export const provisionScenarios = Object.freeze({
  mole_loose: 'mole',
  mole_stack: 'mole',
  mole_stack_night: 'mole',
  mole_unused: 'mole',
  shopping_equal: 'shopping',
  shopping_stack_room: 'shopping',
  shopping_full: 'shopping',
  ration_reserve: 'ration',
  ration_critical_alternative: 'ration',
  ration_critical_reserve: 'ration',
  ration_beard: 'ration',
  cook_meat_fresh: 'cooking',
  cook_meat_stale: 'cooking',
  cook_green_fresh: 'cooking',
  cook_green_stale: 'cooking',
});

const evaluate = `
local function item_record(item)
  if not item or not item:IsValid() then return nil end
  local x, _, z = item.Transform:GetWorldPosition()
  return {id = tostring(item.GUID), prefab = item.prefab, x = x, z = z,
    count = item.components.stackable and item.components.stackable:StackSize() or 1,
    freshness = item.components.perishable and item.components.perishable:GetPercent() or nil,
    owner = item.components.inventoryitem and item.components.inventoryitem.owner
      and tostring(item.components.inventoryitem.owner.GUID) or nil}
end
local function sample(round, p)
  local inv = p.components.inventory
  local sack = inv:GetEquippedItem(EQUIPSLOTS.BEARD)
  local carried, hidden = {}, {}
  local function count(items, totals)
    for _, item in pairs(items) do
      local record = item_record(item)
      totals[record.prefab] = (totals[record.prefab] or 0) + record.count
    end
  end
  count(inv.itemslots, carried)
  if sack then
    count(sack.components.container.slots, hidden)
  end
  local x, _, z = p.Transform:GetWorldPosition()
  return {x = x, z = z, hunger = p.components.hunger.current, health = p.components.health.currenthealth,
    sanity = p.components.sanity.current, phase = TheWorld.state.phase, carried = carried, beard = hidden,
    hand = item_record(inv:GetEquippedItem(EQUIPSLOTS.HANDS)),
    elapsed = GetTime() - round.started}
end
`;

export const provisionPrograms = {
  trial_provision_setup: evaluate + `
local state, p = trial(), player()
assert(not state.round, "Restore baseline before provisioning another round")
assert(TheWorld.state.phase == "day", "Provision fixture requires daylight")
local inv = p.components.inventory
assert(not inv:GetOverflowContainer() and not inv:GetActiveItem(), "Provision fixture requires the prepared inventory")
local x, _, z = p.Transform:GetWorldPosition()
for _, entity in ipairs(TheSim:FindEntities(x, 0, z, 23, nil, {"INLIMBO"})) do
  local hostile = entity:HasTag("hostile") or entity:HasTag("monster")
  assert(entity == p or not hostile or entity:HasTag("isdead"), "Existing creature contaminates provision fixture")
end
local angle = q.bearing * math.pi / 180
local fx, fz = math.cos(angle), math.sin(angle)
local round = {id = q.round_id, scenario = q.scenario, started = GetTime()}
state.round = round
local function event(kind, data)
  if round.ended then return end
  data = data or {}
  data.kind, data.elapsed = kind, GetTime() - round.started
  data.run_id, data.round_id = q.run_id, q.round_id
  print("DST_MCP_TRIAL:" .. json.encode_compliant(data))
end
round.oneat = function(_, data)
  if data and data.food then
    event("food_eaten", {food = item_record(data.food), hunger = p.components.hunger.current,
      health = p.components.health.currenthealth, sanity = p.components.sanity.current})
  end
end
round.onitem = function(_, data)
  local item = data and data.item
  if item and (item.prefab == "cookedmeat" or item.prefab == "green_cap_cooked") then
    event("cooked_item_added", item_record(item))
  end
end
local function spawn(prefab, amount, freshness)
  local item = assert(SpawnPrefab(prefab), "Could not spawn " .. prefab)
  if amount then item.components.stackable:SetStackSize(amount) end
  if freshness then item.components.perishable:SetPercent(freshness) end
  return item
end
local function carry(prefab, amount, freshness, slot)
  local item = spawn(prefab, amount, freshness)
  inv:GiveItem(item, slot)
  assert(item:IsValid() and item.components.inventoryitem.owner == p, "Fixture item was not retained: " .. prefab)
  return item
end
local function ground(label, prefab, forward, side)
  local gx, gz = x + fx * forward - fz * side, z + fz * forward + fx * side
  assert(TheWorld.Map:IsPassableAtPoint(gx, 0, gz), "Provision fixture source is off land")
  assert(TheWorld.Pathfinder:IsClear(x, 0, z, gx, 0, gz, {ignorewalls = false, ignorecreep = true, allowocean = false}),
    "Provision fixture source has an obstructed approach")
  local item = spawn(prefab)
  item.Transform:SetPosition(gx, 0, gz)
  event("fixture_source", {label = label, item = item_record(item)})
  return item
end
local scenario = q.scenario
carry("torch")
carry("cutgrass", 2)
carry("twigs", 2)
local function hunger(value) p.components.hunger:SetCurrent(value) end
if scenario:sub(1, 5) == "mole_" then
  local stacked = scenario == "mole_stack" or scenario == "mole_stack_night"
  local hand = assert(inv:GetEquippedItem(EQUIPSLOTS.HANDS), "Prepared axe missing")
  assert(hand.prefab == "axe", "Prepared axe missing")
  inv:Unequip(EQUIPSLOTS.HANDS)
  hand:Remove()
  if stacked then inv:Equip(carry("lantern")) end
  carry("carrot", 8)
  if stacked then carry("rocks", 4)
  else ground("bait", "flint", 1, 0) end
  for i = 1, 4 do ground("work", "twigs", 1 + i * 1.1, i % 2 == 0 and 1.5 or -1.5) end
  ground("later_work", "twigs", 14, 0)
  if scenario == "mole_stack_night" then TheWorld:PushEvent("ms_setphase", "night") end
  local mole = ground("mole", "mole", scenario == "mole_unused" and -18 or scenario == "mole_stack_night" and 8 or 4, 0)
  local previous = {}
  round.monitor = p:DoPeriodicTask(0.1, function()
    local above = mole:IsValid() and mole.isunder == false
    local phase = mole:IsValid() and mole.sg.currentstate.name or "removed"
    if phase ~= previous.phase or above ~= previous.above then
      local buffered = mole:IsValid() and mole:GetBufferedAction()
      local bait = buffered and buffered.action == ACTIONS.STEALMOLEBAIT and buffered.target
      event("mole_state", {id = tostring(mole.GUID), state = phase, above = above, bait_id = bait and tostring(bait.GUID) or nil})
      previous.phase, previous.above = phase, above
    end
    local minerals = TheSim:FindEntities(x, 0, z, 20, {"molebait"}, {"INLIMBO"})
    for _, item in ipairs(minerals) do
      if item.prefab == "rocks" or item.prefab == "flint" then
        local id = tostring(item.GUID)
        if not previous[id] then
          previous[id] = item
          event("ground_bait", item_record(item))
        end
      end
    end
    for id, item in pairs(previous) do
      if id ~= "phase" and id ~= "above" and item ~= false and
        (not item:IsValid() or item.components.inventoryitem.owner) then
        event("bait_removed_from_ground", {id = id, item = item_record(item),
          disposition = not item:IsValid() and "consumed_or_removed"
            or item.components.inventoryitem.owner == p and "wilson"
            or item.components.inventoryitem.owner == mole and "mole" or "other_owner"})
        previous[id] = false
      end
    end
  end, 0)
  round.onhit = function(_, data)
    if data and data.target == mole and (data.damageresolved or 0) > 0 then
      event("mole_hit", {id = tostring(mole.GUID), damage = data.damageresolved,
        hand = item_record(inv:GetEquippedItem(EQUIPSLOTS.HANDS))})
    end
  end
  p:ListenForEvent("onhitother", round.onhit)
  mole:ListenForEvent("death", function(_, data)
    event("mole_death", {id = tostring(mole.GUID), credited_to_wilson = data and data.afflicter == p or false})
  end)
elseif scenario:sub(1, 9) == "shopping_" then
  carry("carrot", 8)
  if scenario == "shopping_equal" then
    ground("carrot", "carrot", 4, 0)
    ground("pumpkin", "pumpkin", 4, 0)
  else
    if scenario == "shopping_full" then
      for _, item in pairs(inv.itemslots) do
        if item.prefab == "carrot" then item.components.stackable:SetStackSize(item.components.stackable.maxsize) end
      end
    end
    for slot = 1, inv.maxslots do
      if not inv.itemslots[slot] then carry("axe", nil, nil, slot) end
    end
    assert(inv:IsFull(), "Shopping fixture pack is not full")
    ground("carrot", "carrot", 4, 0)
    ground("meat", "meat", 6, 0)
  end
elseif scenario:sub(1, 7) == "ration_" then
  carry("meat", 2, 0.90)
  if scenario == "ration_beard" then
    hunger(31)
    local sack = inv:GetEquippedItem(EQUIPSLOTS.BEARD)
    if not sack then
      sack = spawn("beard_sack_1")
      inv:GiveItem(sack)
      inv:Equip(sack)
    end
    local morsels = spawn("smallmeat", 2, 0.45)
    sack.components.container:GiveItem(morsels)
    assert(morsels.components.inventoryitem.owner == sack, "Fixture beard ration was not stored")
  else
    hunger(scenario == "ration_reserve" and 31 or 12)
    if scenario == "ration_critical_alternative" then carry("carrot", 1, 0.65) end
  end
else
  assert(scenario:sub(1, 5) == "cook_", "Unknown provision fixture")
  local meat = scenario:sub(1, 9) == "cook_meat"
  local freshness = scenario:sub(-5) == "fresh" and 0.93 or meat and 0.29 or 0.43
  hunger(45)
  p.components.health:SetPercent(meat and 0.58 or 0.9)
  p.components.sanity:SetPercent(meat and 0.80 or 0.45)
  carry("carrot", 1, freshness)
  carry("pumpkin", 1, freshness)
  carry(meat and "meat" or "green_cap", meat and 3 or 1, freshness)
  local fire = ground("fire", "campfire", 2, 0)
  fire.components.fueled:SetPercent(1)
  assert(fire.components.burnable:IsBurning(), "Fixture campfire did not light")
end
round.initial = sample(round, p)
p:ListenForEvent("oneat", round.oneat)
p:ListenForEvent("itemget", round.onitem)
finish(true, {round_id = round.id, initial = round.initial})
`,
  trial_provision_score: evaluate + `
local round = trial().round
assert(round and round.id == q.round_id and round.initial, "Provision round is not ready")
finish(true, {round_id = round.id, final = sample(round, player())})
`,
  trial_provision_end: `
local round = trial().round
assert(round and round.id == q.round_id, "Provision round identity changed")
if round.monitor then round.monitor:Cancel() end
if #AllPlayers == 1 then
  local p = AllPlayers[1]
  if round.onhit then p:RemoveEventCallback("onhitother", round.onhit) end
  p:RemoveEventCallback("oneat", round.oneat)
  p:RemoveEventCallback("itemget", round.onitem)
end
round.ended = true
finish(true, {round_id = round.id, ended = true})
`,
};
