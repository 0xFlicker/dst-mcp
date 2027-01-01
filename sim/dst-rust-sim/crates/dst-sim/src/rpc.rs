//! Client-to-server RPC command queue delivered during Tick Step 1 (`WallUpdate`) so
//! `dst-rl` and parity scripts drive Wilson through native DST player actions/RPCs.

use dst_core::Guid;
use mlua::{Function, Lua, Table};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Authoritative client RPC payloads executed on the active player entity during Step 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SimRpc {
    DirectWalking { dx: f32, dz: f32 },
    StopWalking,
    LeftClick {
        action_name: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
    },
    RightClick {
        action_name: String,
        x: f32,
        z: f32,
        target: Option<Guid>,
    },
    AttackButton {
        target: Option<Guid>,
        force: bool,
    },
    UseItemFromInvTile {
        action_name: String,
        item: Guid,
    },
    DropItemFromInvTile {
        item: Guid,
        single: bool,
    },
    ControllerUseItemOnItemFromInvTile {
        action_name: String,
        item: Guid,
        active_item: Guid,
    },
    ControllerUseItemOnSceneFromInvTile {
        action_name: String,
        item: Guid,
        target: Guid,
    },
    MakeRecipeFromMenu {
        recipe_name: String,
    },
    /// Executes an arbitrary scenario-driver Lua snippet at `deliver_tick` (for parity tests).
    EvalLua(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueuedRpc {
    pub deliver_tick: u64,
    pub rpc: SimRpc,
}

/// Strictly monotonic FIFO delivery queue (Lag-Comp-OFF RTT ordering).
#[derive(Clone, Debug, Default)]
pub struct SimRpcQueue {
    queue: VecDeque<QueuedRpc>,
    last_deliver_tick: u64,
}

impl SimRpcQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues `rpc` for delivery at `max(deliver_tick, last_deliver_tick)` (FIFO invariant).
    pub fn push(&mut self, deliver_tick: u64, rpc: SimRpc) -> u64 {
        let actual = deliver_tick.max(self.last_deliver_tick);
        self.last_deliver_tick = actual;
        self.queue.push_back(QueuedRpc {
            deliver_tick: actual,
            rpc,
        });
        actual
    }

    /// Drains all RPCs whose `deliver_tick <= current_tick` in exact FIFO order.
    pub fn drain_due(&mut self, current_tick: u64, out: &mut Vec<QueuedRpc>) {
        while let Some(front) = self.queue.front() {
            if front.deliver_tick <= current_tick {
                if let Some(item) = self.queue.pop_front() {
                    out.push(item);
                }
            } else {
                break;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn clear(&mut self) {
        self.queue.clear();
        self.last_deliver_tick = 0;
    }
}

/// VM-local handlers share the eligibility predicates below. Only the function
/// objects are cached. All entity, component and ownership checks run on delivery.
pub(crate) struct RpcHandlers {
    pub walk: Function,
    pub stop: Function,
    pub click: Function,
    pub attack: Function,
    pub use_item: Function,
    pub drop_item: Function,
    pub apply_to_item: Function,
    pub apply_to_scene: Function,
    pub craft: Function,
}

impl RpcHandlers {
    pub fn compile(lua: &Lua) -> mlua::Result<Self> {
        let handlers: Table = lua.load(RPC_DISPATCH_LUA).set_name("@dst_sim_rpc").eval()?;
        Ok(Self {
            walk: handlers.raw_get("walk")?,
            stop: handlers.raw_get("stop")?,
            click: handlers.raw_get("click")?,
            attack: handlers.raw_get("attack")?,
            use_item: handlers.raw_get("use_item")?,
            drop_item: handlers.raw_get("drop_item")?,
            apply_to_item: handlers.raw_get("apply_to_item")?,
            apply_to_scene: handlers.raw_get("apply_to_scene")?,
            craft: handlers.raw_get("craft")?,
        })
    }
}

/// Shared Lua arrival-time eligibility guards matching DST Build `768999` `inventory.lua`,
/// `simutil.lua` (`CanEntitySeeTarget`), and `actions.lua` (`F-006`).
const RPC_DISPATCH_LUA: &str = r#"
local function is_player_alive_and_acting(player)
    if not (player and player:IsValid()) then
        return false
    end
    if player:HasTag("playerghost") then
        return false
    end
    if player.components == nil or player.components.inventory == nil then
        return false
    end
    if player.components.health and player.components.health:IsDead() then
        return false
    end
    if player.components.freezable and player.components.freezable:IsFrozen() then
        return false
    end
    if player.sg and (player.sg:HasStateTag("dead") or player.sg:HasStateTag("sleeping") or player.sg:HasStateTag("frozen")) then
        return false
    end
    return true
end

local function is_player_busy(player)
    return player:HasTag("busy") or (player.sg ~= nil and player.sg:HasStateTag("busy"))
end

local function is_player_riding(player)
    if player == nil then
        return false
    end
    if player.replica and player.replica.rider and player.replica.rider.IsRiding
        and player.replica.rider:IsRiding() == true
    then
        return true
    end
    if player.components and player.components.rider and player.components.rider.IsRiding
        and player.components.rider:IsRiding() == true
    then
        return true
    end
    return false
end

local function is_player_heavy_lifting(player)
    if player == nil then
        return false
    end
    if player.replica and player.replica.inventory and player.replica.inventory.IsHeavyLifting
        and player.replica.inventory:IsHeavyLifting() == true
    then
        return true
    end
    if player.components and player.components.inventory and player.components.inventory.IsHeavyLifting
        and player.components.inventory:IsHeavyLifting() == true
    then
        return true
    end
    return false
end

local function is_accessible_item(player, obj, require_grand_owner)
    if not (obj and obj:IsValid() and obj.components and obj.components.inventoryitem) then
        return false
    end
    local inv = player.components.inventory
    if inv == nil or not inv:CanAccessItem(obj) then
        return false
    end
    if require_grand_owner then
        local ii = obj.components.inventoryitem
        if not ii:IsHeldBy(player) and ii:GetGrandOwner() ~= player then
            return false
        end
    end
    return true
end

local function can_add_fuel_authoritative(player, target_ent, fuel_item, expect_wet)
    local fueled = target_ent and target_ent.components and target_ent.components.fueled
    if not (fueled and fueled.accepting) then
        return false
    end
    if not (fuel_item and fuel_item.components and (fuel_item.components.fuel or fuel_item.components.fueler)) then
        return false
    end
    if not fueled:CanAcceptFuelItem(fuel_item) then
        return false
    end
    if fueled.cantakefuelitemfn and not fueled.cantakefuelitemfn(target_ent, fuel_item, player) then
        return false
    end
    local is_wet = fuel_item.GetIsWet ~= nil and fuel_item:GetIsWet() == true
    if is_wet ~= expect_wet then
        return false
    end
    return true
end

local function can_repair_authoritative(target_ent, mat_item)
    local rep = target_ent and target_ent.components and target_ent.components.repairable
    local mat = mat_item and mat_item.components and mat_item.components.repairer
    if not (rep and mat and rep.repairmaterial ~= nil and rep.repairmaterial == mat.repairmaterial) then
        return false
    end
    local v = rep.repairmaterial
    local mode_ok = (mat_item:HasTag("work_"..v) and target_ent:HasTag("workrepairable"))
        or (mat_item:HasTag("health_"..v) and target_ent:HasTag("healthrepairable"))
        or (mat_item:HasTag("freshen_"..v) and target_ent:HasAnyTag("fresh", "stale", "spoiled"))
        or (mat_item:HasTag("finiteuses_"..v) and target_ent:HasTag("finiteusesrepairable"))
    if not mode_ok then
        return false
    end
    if rep.testvalidrepairfn and not rep.testvalidrepairfn(target_ent, mat_item) then
        return false
    end
    return true
end

local function can_player_see_target(player, tgt)
    if not (tgt and tgt:IsValid() and not tgt:IsInLimbo()) then
        return false
    end
    if CanEntitySeeTarget ~= nil then
        return CanEntitySeeTarget(player, tgt)
    end
    return true
end

local rpc = {}

function rpc.walk(pg, dx, dz)
    local p = Ents[pg]
    if p and p.components and p.components.locomotor then
        local angle = math.atan2(-dz, dx) * RADIANS
        p.components.locomotor:RunInDirection(angle)
    end
end

function rpc.stop(pg)
    local p = Ents[pg]
    if p and p.components and p.components.locomotor then
        p.components.locomotor:Stop()
    end
end

function rpc.click(pg, act_name, x, z, tguid, is_right)
    local p = Ents[pg]
    local act = ACTIONS and ACTIONS[act_name]
    if not (p and act and p.components and p.components.locomotor) then
        return
    end
    if act == ACTIONS.TOSS then
        if is_right ~= true then
            return
        end
        if not (is_player_alive_and_acting(p) and not is_player_busy(p)) then
            return
        end
        if tguid ~= 0 or type(x) ~= "number" or type(z) ~= "number" or x ~= x or z ~= z then
            return
        end
        local inv = p.components.inventory
        if not inv or (inv.GetActiveItem and inv:GetActiveItem() ~= nil) then
            return
        end
        local tool = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
        if not (tool and tool:IsValid()) then
            return
        end
        local eq = tool.components.equippable
        local stu = p.components.skilltreeupdater
        local fueled = tool.components.fueled
        local restricted = eq ~= nil and (
            (eq.IsRestricted ~= nil and eq:IsRestricted(p))
            or (eq.restrictedtag ~= nil and not p:HasTag(eq.restrictedtag))
        )
        local can_toss = eq ~= nil
            and eq:IsEquipped()
            and eq.equipslot == EQUIPSLOTS.HANDS
            and not eq:ShouldPreventUnequipping()
            and not restricted
            and tool:HasTag("torch")
            and tool:HasTag("special_action_toss")
            and tool.components.complexprojectile ~= nil
            and (fueled == nil or not fueled:IsEmpty())
            and stu ~= nil
            and stu.IsActivated ~= nil
            and stu:IsActivated("wilson_torch_7") == true
        if not can_toss then
            return
        end
        local px, _, pz = p.Transform:GetWorldPosition()
        local dx, dz = x - px, z - pz
        if dx * dx + dz * dz > 64.0 then
            return
        end
        local map = TheWorld and TheWorld.Map
        if map ~= nil and not map:IsPassableAtPoint(x, 0, z) then
            return
        end
        local ba = BufferedAction(p, nil, ACTIONS.TOSS, tool, Vector3(x, 0, z))
        p.components.locomotor:PushAction(ba, true)
        return
    end
    if act == ACTIONS.CASTSPELL and tguid == 0 then
        if is_right ~= true or not (is_player_alive_and_acting(p) and not is_player_busy(p)) then
            return
        end
        if type(x) ~= "number" or type(z) ~= "number" or x ~= x or z ~= z then
            return
        end
        local inv = p.components.inventory
        if not inv or (inv.GetActiveItem and inv:GetActiveItem() ~= nil) then
            return
        end
        local tool = inv:GetEquippedItem(EQUIPSLOTS.HANDS)
        if not (tool and tool:IsValid() and tool.components.spellcaster and tool:HasTag("castonpoint") and not tool:HasTag("nomagiccast")) then
            return
        end
        local ba = BufferedAction(p, nil, ACTIONS.CASTSPELL, tool, Vector3(x, 0, z))
        p.components.locomotor:PushAction(ba, true)
        return
    end
    local tgt = tguid > 0 and Ents[tguid] or nil
    local tool = p.components.inventory and p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) or nil
    local ba = BufferedAction(p, tgt, act, tool, Vector3(x, 0, z))
    p.components.locomotor:PushAction(ba, true)
end

function rpc.attack(pg, tguid, force)
    local p = Ents[pg]
    local tgt = tguid > 0 and Ents[tguid] or nil
    if p and tgt and p.components and p.components.locomotor then
        local ba = BufferedAction(p, tgt, ACTIONS.ATTACK, nil, nil, nil, nil, force)
        p.components.locomotor:PushAction(ba, true)
    end
end

function rpc.use_item(pg, act_name, iguid)
    local p = Ents[pg]
    local item = Ents[iguid]
    local act = ACTIONS and ACTIONS[act_name]
    if not (act and is_player_alive_and_acting(p) and not is_player_busy(p)) then
        return
    end
    if not is_accessible_item(p, item, true) then
        return
    end
    if act == ACTIONS.EQUIP then
        local eq = item.components.equippable
        if eq and not eq:IsEquipped() then
            local restricted = (eq.IsRestricted ~= nil and eq:IsRestricted(p))
                or (eq.restrictedtag ~= nil and not p:HasTag(eq.restrictedtag))
            local heavy_blocked = p.components.inventory.noheavylifting and item:HasTag("heavy")
            local old_item = p.components.inventory:GetEquippedItem(eq.equipslot)
            local old_locked = old_item ~= nil
                and old_item.components.equippable ~= nil
                and old_item.components.equippable:ShouldPreventUnequipping()
            if not restricted and not heavy_blocked and not old_locked then
                p.components.inventory:Equip(item)
            end
        end
    elseif act == ACTIONS.UNEQUIP then
        local eq = item.components.equippable
        if eq and eq:IsEquipped() and not eq:ShouldPreventUnequipping() then
            if item.components.inventoryitem.cangoincontainer
                and not (GetGameModeProperty and GetGameModeProperty("non_item_equips"))
            then
                p.components.inventory:GiveItem(item)
            else
                p.components.inventory:DropItem(item, true, true)
            end
        end
    elseif p.components.locomotor then
        local eligible = false
        if act == ACTIONS.EAT then
            eligible = item.components.edible ~= nil
                and p.components.eater ~= nil
                and p.components.eater:CanEat(item)
        elseif act == ACTIONS.HEAL then
            eligible = (item.components.healer ~= nil or item.components.maxhealer ~= nil)
                and p.components.health ~= nil
        elseif act == ACTIONS.PLAY then
            eligible = item.components.instrument ~= nil
        elseif act == ACTIONS.READ then
            eligible = (item.components.book ~= nil and p.components.reader ~= nil)
                or item.components.simplebook ~= nil
        elseif act == ACTIONS.CASTSPELL then
            eligible = item.components.spellcaster ~= nil and item:HasTag("castfrominventory") and not item:HasTag("nomagiccast")
        elseif act == ACTIONS.TURNON or act == ACTIONS.TURNOFF then
            -- Build 768999 `componentactions.lua:2768-2781`: held equippable machines
            -- (e.g. lantern) MUST still be equipped at arrival time!
            local m = item.components.machine
            local eq = item.components.equippable
            local can_toggle_held = m ~= nil
                and m.enabled
                and not m.oncooldown
                and not item:HasTag("fueldepleted")
                and not item:HasTag("groundonlymachine")
                and (eq == nil or eq:IsEquipped())
            if can_toggle_held then
                if act == ACTIONS.TURNON then
                    eligible = not m:IsOn()
                else
                    eligible = m:IsOn()
                end
            end
        elseif act == ACTIONS.USEITEM then
            eligible = (item.components.toggleableitem ~= nil and item.components.toggleableitem:CanInteract(p))
                or (item.components.useableitem ~= nil and item.components.useableitem:CanInteract(p))
        end
        if eligible then
            local ba = BufferedAction(p, nil, act, item)
            p.components.locomotor:PushAction(ba, true)
        end
    end
end

function rpc.drop_item(pg, iguid, single)
    local p = Ents[pg]
    local item = Ents[iguid]
    if not (is_player_alive_and_acting(p) and not is_player_busy(p)) then
        return
    end
    if not is_accessible_item(p, item, true) then
        return
    end
    if item:HasTag("cannotdrop") then
        return
    end
    local eq = item.components.equippable
    if eq and eq:IsEquipped() and eq:ShouldPreventUnequipping() then
        return
    end
    local wholestack = (not single)
        and not (item.components.stackable and item.components.stackable.forcedropsingle)
    if item.components.inventoryitem.islockedinslot
        and (wholestack or not (item.components.stackable and item.components.stackable:IsStack()))
    then
        return
    end
    p.components.inventory:DropItem(item, wholestack)
end

function rpc.apply_to_item(pg, act_name, iguid, aguid)
    local p = Ents[pg]
    local item = Ents[iguid]
    local active_item = Ents[aguid]
    local act = ACTIONS and ACTIONS[act_name]
    if not (act and p and p.components and p.components.locomotor
        and is_player_alive_and_acting(p) and not is_player_busy(p))
    then
        return
    end
    if item == active_item
        or not is_accessible_item(p, item, true)
        or not is_accessible_item(p, active_item, true)
    then
        return
    end
    local riding = is_player_riding(p)
    local heavy = is_player_heavy_lifting(p)
    local eligible = false
    if act == ACTIONS.ADDFUEL then
        eligible = can_add_fuel_authoritative(p, item, active_item, false)
    elseif act == ACTIONS.ADDWETFUEL then
        eligible = can_add_fuel_authoritative(p, item, active_item, true)
    elseif act == ACTIONS.REPAIR then
        -- Build 768999 componentactions.lua:1690-1696: mounted allows owned held
        -- targets; unmounted blocks REPAIR while heavy lifting.
        eligible = (riding or not heavy) and can_repair_authoritative(item, active_item)
    elseif act == ACTIONS.SEW then
        -- Build 768999 componentactions.lua:1717-1723: mounted allows owned held targets.
        eligible = active_item.components.sewing ~= nil and item:HasTag("needssewing")
    elseif act == ACTIONS.FEED then
        eligible = item.components.eater ~= nil
            and active_item.components.edible ~= nil
            and item.components.eater:CanEat(active_item)
    elseif act == ACTIONS.STORE or act == ACTIONS.GIVE then
        eligible = item.components.container ~= nil
            and item.components.container:CanTakeItemInSlot(active_item)
    end
    if eligible then
        local ba = BufferedAction(p, item, act, active_item)
        p.components.locomotor:PushAction(ba, true)
    end
end

function rpc.apply_to_scene(pg, act_name, iguid, tguid)
    local p = Ents[pg]
    local item = Ents[iguid]
    local tgt = Ents[tguid]
    local act = ACTIONS and ACTIONS[act_name]
    if not (act and p and p.components and p.components.locomotor
        and is_player_alive_and_acting(p) and not is_player_busy(p))
    then
        return
    end
    if not is_accessible_item(p, item, true) then
        return
    end
    if not can_player_see_target(p, tgt) then
        return
    end
    local riding = is_player_riding(p)
    local heavy = is_player_heavy_lifting(p)
    local eligible = false
    if act == ACTIONS.ADDFUEL then
        eligible = can_add_fuel_authoritative(p, tgt, item, false)
    elseif act == ACTIONS.ADDWETFUEL then
        eligible = can_add_fuel_authoritative(p, tgt, item, true)
    elseif act == ACTIONS.COOK then
        eligible = tgt.components.cooker ~= nil
            and item.components.cookable ~= nil
            and tgt.components.cooker:CanCook(item, p)
    elseif act == ACTIONS.REPAIR then
        -- Build 768999 componentactions.lua:1690-1696: world targets are not owned
        -- in inventory, so both riding and unmounted heavy lifting reject REPAIR.
        eligible = (not riding) and (not heavy) and can_repair_authoritative(tgt, item)
    elseif act == ACTIONS.SEW then
        -- Build 768999 componentactions.lua:1717-1723: riding rejects world SEW.
        eligible = (not riding) and item.components.sewing ~= nil and tgt:HasTag("needssewing")
    elseif act == ACTIONS.GIVE then
        eligible = tgt.components.trader ~= nil
            and tgt.components.trader:AbleToAccept(item, p)
    elseif act == ACTIONS.STORE then
        eligible = tgt.components.container ~= nil
            and tgt.components.container:CanTakeItemInSlot(item)
    elseif act == ACTIONS.DEPLOY then
        eligible = item.components.deployable ~= nil
            and item.components.deployable:CanDeploy(tgt:GetPosition(), nil, p)
    elseif act == ACTIONS.HEAL then
        eligible = (item.components.healer ~= nil or item.components.maxhealer ~= nil)
            and tgt.components.health ~= nil
            and not tgt.components.health:IsDead()
    elseif act == ACTIONS.FEED then
        eligible = tgt.components.eater ~= nil
            and item.components.edible ~= nil
            and tgt.components.eater:CanEat(item)
    end
    if eligible then
        local pos = (act == ACTIONS.DEPLOY) and tgt:GetPosition() or nil
        local ba = BufferedAction(p, tgt, act, item, pos)
        p.components.locomotor:PushAction(ba, true)
    end
end

function rpc.craft(pg, rname)
    local p = Ents[pg]
    local rec = AllRecipes and AllRecipes[rname]
    if is_player_alive_and_acting(p) and not is_player_busy(p)
        and rec and p.components and p.components.builder
    then
        p.components.builder:MakeRecipeFromMenu(rec)
    end
end

return rpc
"#;
