local env, context = {GLOBAL=TEST_CONTEXT.G}, TEST_CONTEXT
assert(load(DST_COOKING_SOURCE, "@mod/scripts/dst_mcp/cooking.lua", "t", env))()
local G, player = context.G, context.G.ThePlayer
local clock, opened, done, cooking, click_count, dish_count = 0, false, false, false, 0, 0
local transfers, actions, slots = {}, {}, {}
local function entity(id, name, count)
    local v = {GUID=id, prefab=name, count=count, replica={}}
    v.replica.stackable = {StackSize=function() return v.count end}
    return v
end
local inventory_items = {entity(11,"monstermeat",2), entity(12,"twigs",9)}
local pack_items = {entity(13,"berries",3)}
local pot = {GUID=110, prefab="cookpot", Transform={GetWorldPosition=function() return 3,0,2 end},
    HasTag=function(_,name) return name=="donecooking" and done end, replica={}}
G.Ents[pot.GUID] = pot
local function source(items)
    return {IsBusy=function() return false end,
        GetItemInSlot=function(_,i) return items[i] end,
        MoveItemFromCountOfSlot=function(_,i,target,num)
            assert(target==pot and num==1 and items[i].count>=1)
            transfers[#transfers+1] = items[i]
        end}
end
local main, pack = source(inventory_items), source(pack_items)
main.GetActiveItem = function() return nil end
main.GetOverflowContainer = function() return pack end
player.replica.inventory = main
local button = {validfn=function() return #slots==4 end, fn=function(target, who)
    assert(target==pot and who==player); click_count=click_count+1
end}
pot.replica.container = {GetNumSlots=function() return 4 end, IsBusy=function() return false end,
    CanBeOpened=function() return not cooking and not done end, IsOpenedBy=function() return opened end,
    GetItemInSlot=function(_,slot) return slots[slot] end, GetWidget=function() return {buttoninfo=button} end}
local function view()
    local data = {counts={meatballs=dish_count},items={}}
    for _, group in ipairs({{"inventory",inventory_items},{"backpack",pack_items}}) do
        for i,v in ipairs(group[2]) do
            if v.count>0 then
                data.items[#data.items+1]={item_id=tostring(v.GUID),prefab=v.prefab,location=group[1],slot=i,count=v.count}
                data.counts[v.prefab]=(data.counts[v.prefab] or 0)+v.count
            end
        end
    end
    return data
end
local controller = env.DST_MCP_Cooking({visible=function(target) return target==pot end,
    now=function() return clock end, inventory=view, require_resource_approach=function() end,
    action_for=function(_,verb) return verb end, perform=function(verb) actions[#actions+1]=verb end})
local cmd = {id="meal", owner_id="test",verb="cook_meatballs",args={target_id="110"}}
local job = controller.start(cmd)
assert(actions[1]=="RUMMAGE" and job.phase=="opening")
assert(controller.update(job)==nil and #transfers==0)
opened=true
for i=1,4 do
    controller.update(job)
    assert(#transfers==i and transfers[i].prefab==(i==1 and "monstermeat" or "berries"))
    controller.update(job)
    assert(#transfers==i and click_count==0, "A pending transfer was duplicated")
    slots[i]=entity(90+i,transfers[i].prefab,1)
    controller.update(job)
    assert(#transfers==i and click_count==0, "Pot slot replication alone advanced an unconfirmed transfer")
    transfers[i].count=transfers[i].count-1
end
controller.update(job)
assert(click_count==1 and job.phase=="cooking" and inventory_items[1].count==1)
opened=false; cooking=true; slots={}
-- A second command after interruption recognizes this pot's witnessed batch.
job=controller.start(cmd)
clock=20; assert(controller.update(job)==nil and #actions==1 and click_count==1)
done=true; cooking=false
assert(controller.update(job)==nil and actions[2]=="HARVEST")
done=false
assert(controller.update(job)==nil and #actions==2, "Harvest needs a meal in Wilson's inventory")
dish_count=1
local result=controller.update(job)
assert(result.product=="meatballs" and result.gained==1 and result.harvested)
assert(result.ingredients.monstermeat==1 and result.ingredients.berries==3)

-- A command cannot claim another pot's ready meal. Unknown or insufficient
-- ingredients cause no deposits. A partial loading interruption is resumable.
done=true; assert(not pcall(controller.start,cmd)); done=false; opened=true
slots={entity(80,"twigs",1)}
assert(not pcall(controller.update,controller.start(cmd)))
slots={}; assert(not pcall(controller.update,controller.start(cmd)))
assert(#transfers==4 and click_count==1)
slots={entity(91,"monstermeat",1),entity(92,"berries",1),entity(93,"berries",1)}
pack_items[1].count=1
job=controller.start(cmd);controller.update(job)
assert(#transfers==5 and transfers[5].prefab=="berries")
clock=27
assert(not pcall(controller.update,job), "Missing source and destination confirmations should fail")
