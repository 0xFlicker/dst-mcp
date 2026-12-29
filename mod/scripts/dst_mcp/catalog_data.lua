-- Static prefab, species, weapon, food, and terrain lookup tables for Constant Mind / DST MCP.
-- 100% DST Client Mod Sandbox & `strict.lua` legal (all stdlib bound from GLOBAL).
local G = GLOBAL
local _pairs = G.pairs

local M = {}

M.products = {
    sapling = "twigs", grass = "cutgrass", carrot_planted = "carrot",
    twigs = "twigs", cutgrass = "cutgrass", carrot = "carrot", pumpkin = "pumpkin", pumpkin_cooked = "pumpkin_cooked",
    berrybush = "berries", berrybush2 = "berries", berrybush_juicy = "berries_juicy",
    berries = "berries", berries_juicy = "berries_juicy", seeds = "seeds", flower = "petals", petals = "petals",
    cactus = "cactus_meat", oasis_cactus = "cactus_meat", cactus_meat = "cactus_meat", cactus_meat_cooked = "cactus_meat_cooked",
    flint = "flint", rocks = "rocks", goldnugget = "goldnugget", log = "log",
    pinecone = "pinecone", acorn = "acorn", silk = "silk", spidergland = "spidergland",
    smallmeat = "smallmeat", cookedsmallmeat = "cookedsmallmeat", cookedmeat = "cookedmeat",
    monstermeat = "monstermeat", nitre = "nitre", panflute = "panflute",
    backpack = "backpack", butterflywings = "butterflywings", butter = "butter",
    torch = "torch", lantern = "lantern", lightbulb = "lightbulb", charcoal = "charcoal", meatballs = "meatballs", meat = "meat", pigskin = "pigskin", boards = "boards", cutstone = "cutstone",
    transistor = "transistor", livinglog = "livinglog", green_cap = "green_cap", blue_cap = "blue_cap",
    lichen = "cutlichen", cutlichen = "cutlichen", cave_banana_tree = "cave_banana", cave_banana = "cave_banana",
    wormlight_lesser = "wormlight_lesser", wormlight_plant = "wormlight_lesser",
    thulecite = "thulecite", nightmarefuel = "nightmarefuel", redgem = "redgem", bluegem = "bluegem",
    purplegem = "purplegem", yellowgem = "yellowgem", orangegem = "orangegem", greengem = "greengem",
    minotaurhorn = "minotaurhorn", atrium_key = "atrium_key", thulecite_pieces = "thulecite_pieces",
    support_pillar_scaffold_blueprint = "support_pillar_scaffold_blueprint", chesspiece_minotaur_sketch = "chesspiece_minotaur_sketch",
    armorruins = "armorruins", ruinshat = "ruinshat", ruins_bat = "ruins_bat",
    orangestaff = "orangestaff", yellowstaff = "yellowstaff", orangeamulet = "orangeamulet", yellowamulet = "yellowamulet",
}

M.mushroom_caps = {green_mushroom = "green_cap", blue_mushroom = "blue_cap"}
for prefab, cap in _pairs(M.mushroom_caps) do M.products[prefab] = cap end

M.bulb_plants = {flower_cave = 1, flower_cave_double = 2, flower_cave_triple = 3}
for prefab in _pairs(M.bulb_plants) do M.products[prefab] = "lightbulb" end

M.portable_lights = {lantern = true, torch = true}

M.tree_products = {
    evergreen = {"log"}, evergreen_sparse = {"log"}, deciduoustree = {"log"},
    twiggytree = {"log", "twigs"}, evergreen_stump = {"log"},
    livingtree = {"livinglog"}, livingtree_halloween = {"livinglog"},
}

M.charcoal_trees = {
    evergreen = true, evergreen_sparse = true, evergreen_burnt = true,
    deciduoustree = true, deciduoustree_burnt = true, twiggytree = true,
}

M.rock_products = {
    rock1 = {"rocks", "flint", "nitre"}, rock2 = {"rocks", "flint", "goldnugget"},
    cave_entrance = {"rocks", "flint"},
    rock_flintless = {"rocks"}, rock_flintless_med = {"rocks"}, rock_flintless_low = {"rocks"},
    ruins_statue_head = {"thulecite"}, ruins_statue_head_nogem = {"thulecite"},
    ruins_statue_mage = {"thulecite"}, ruins_statue_mage_nogem = {"thulecite"},
}

M.recipe_names = {
    "torch", "axe", "pickaxe", "researchlab", "backpack", "shovel", "rope", "armorwood", "spear", "campfire",
    "researchlab2", "hammer", "boards", "cutstone", "transistor", "hambat", "footballhat",
    "transmute_goldnugget", "transmute_rocks", "transmute_meat", "transmute_smallmeat",
    "goldenaxe", "goldenpickaxe", "lantern", "cookpot", "nightmare_timepiece",
}

M.combat_species = {
    mole = true, butterfly = true, spider = true, spider_warrior = true, tallbird = true, beefalo = true, catcoon = true, slurper = true,
    hound = true, firehound = true, icehound = true, frog = true, pigman = true, bee = true, killerbee = true, monkey = true,
    crawlinghorror = true, terrorbeak = true, crawlingnightmare = true, nightmarebeak = true,
    knight = true, knight_nightmare = true, bishop = true, bishop_nightmare = true, rook = true, rook_nightmare = true,
    lightninggoat = true, otter = true, minotaur = true,
}

-- Full general neural combat roster (minotaur is routed to its dedicated Boss Specialist).
M.combat_rl_species = {
    spider = true, spider_warrior = true, spider_hider = true, spider_spitter = true, spider_dropper = true,
    tallbird = true, beefalo = true, pigman = true, pigguard = true,
    hound = true, firehound = true, icehound = true,
    merm = true, mermguard = true, bee = true, killerbee = true,
    frog = true, butterfly = true, mole = true,
    bunnyman = true, slurtle = true, snurtle = true, worm = true,
    monkey = true,
    knight = true, knight_nightmare = true, bishop = true, bishop_nightmare = true, rook = true, rook_nightmare = true,
    crawlinghorror = true, crawlingnightmare = true, terrorbeak = true, nightmarebeak = true, ruinsnightmare = true,
    bat = true, slurper = true, catcoon = true, lightninggoat = true, otter = true,
}

M.weapons = {hammer = 1, pickaxe = 2, goldenpickaxe = 2, axe = 3, goldenaxe = 3, spear = 4, hambat = 5}

M.hammer_products = {pighead = {"pigskin", "twigs"}, pighouse = {"pigskin", "boards", "cutstone"}}

M.structure_names = {
    researchlab = true, researchlab2 = true, campfire = true, firepit = true, cookpot = true, spiderden = true,
    pighouse = true, pighead = true, pigking = true, resurrectionstone = true, tallbirdnest = true,
    livingtree = true, livingtree_halloween = true, minotaurchest = true,
}

M.cave_destinations = {cave_entrance_open = "caves", cave_exit = "surface"}

M.site_landmarks = {
    multiplayer_portal = true, multiplayer_portal_moonrock = true, wormhole = true,
    cave_entrance = true, cave_entrance_open = true, cave_exit = true, rock_moon = true, rock_moon_shell = true,
    gravestone = true, mound = true,
    lichen = true, daywalker_pillar = true, mushtree_tall = true, mushtree_medium = true, mushtree_small = true,
    monkeybarrel = true, dropperweb = true, ancient_altar = true, ancient_altar_broken = true,
    nightmarelight = true, nightmarefissure = true,
    stalagmite = true, stalagmite_full = true, stalagmite_med = true, stalagmite_low = true,
    stalagmite_tall = true, stalagmite_tall_full = true, stalagmite_tall_med = true, stalagmite_tall_low = true,
}
for prefab in _pairs(M.bulb_plants) do M.site_landmarks[prefab] = true end

M.hazard_species = {
    tallbird = true, tentacle = true, killerbee = true, hound = true,
    firehound = true, icehound = true, merm = true, mermguard = true,
    walrus = true, leif = true, leif_sparse = true,
}

M.terrain_classes = {
    ROCKY = "rocky", METEOR = "rocky", GRASS = "grassland", SAVANNA = "savanna",
    FOREST = "forest", DECIDUOUS = "forest", MARSH = "marsh", DIRT = "dirt",
    DESERT_DIRT = "desert", ROAD = "road", WOODFLOOR = "floor", CARPET = "floor", CHECKER = "floor",
    MUD = "mud", FUNGUS = "fungus", FUNGUSRED = "fungus", FUNGUSGREEN = "fungus",
}

function M.is_sanity_shadow(prefab)
    return prefab == "crawlinghorror" or prefab == "terrorbeak"
end

function M.weapon_damage(G, prefab, freshness)
    local tuning = G and G.TUNING
    if not tuning then return nil end
    if prefab == "spear" then return tuning.SPEAR_DAMAGE end
    if prefab == "hambat" and freshness and tuning.HAMBAT_DAMAGE and tuning.HAMBAT_MIN_DAMAGE_MODIFIER then
        local minimum = tuning.HAMBAT_MIN_DAMAGE_MODIFIER
        return tuning.HAMBAT_DAMAGE * (minimum + (1 - minimum) * freshness)
    end
    return nil
end

function M.food_values(G, prefab)
    local definition = G and G.VEGGIES and G.VEGGIES[prefab]
    if definition then return definition.hunger, definition.health, definition.sanity, definition.perishtime end
    local raw = prefab:match("^(.*)_cooked$")
    definition = raw and G and G.VEGGIES and G.VEGGIES[raw]
    if definition then return definition.cooked_hunger, definition.cooked_health, definition.cooked_sanity, definition.cooked_perishtime end
    local tuning = G and G.TUNING
    if not tuning then return nil end
    if prefab == "seeds" then return tuning.CALORIES_TINY / 2, 0, 0, tuning.PERISH_SUPERSLOW end
    if prefab == "seeds_cooked" then return tuning.CALORIES_TINY / 2, tuning.HEALING_TINY, 0, tuning.PERISH_MED end
    if prefab == "butterflywings" then return tuning.CALORIES_TINY, tuning.HEALING_MEDSMALL, 0, tuning.PERISH_FAST end
    if prefab == "meat" then return tuning.CALORIES_MED, tuning.HEALING_TINY, -(tuning.SANITY_SMALL or 0), tuning.PERISH_FAST end
    if prefab == "cookedmeat" then return tuning.CALORIES_MED, tuning.HEALING_SMALL, 0, tuning.PERISH_MED end
    if prefab == "smallmeat" then return tuning.CALORIES_SMALL, 0, -(tuning.SANITY_SMALL or 0), tuning.PERISH_FAST end
    if prefab == "cookedsmallmeat" then return tuning.CALORIES_SMALL, tuning.HEALING_TINY, 0, tuning.PERISH_MED end
    if prefab == "meatballs" then return tuning.CALORIES_SMALL * 5, tuning.HEALING_SMALL, tuning.SANITY_TINY, tuning.PERISH_MED end
    if prefab == "blue_cap" then return tuning.CALORIES_SMALL, tuning.HEALING_MED, -tuning.SANITY_MED, tuning.PERISH_MED end
    if prefab == "cutlichen" then return tuning.CALORIES_SMALL, tuning.HEALING_SMALL, -tuning.SANITY_TINY, tuning.PERISH_TWO_DAY end
    if prefab == "wormlight_lesser" then return tuning.CALORIES_SMALL, tuning.HEALING_SMALL, -tuning.SANITY_SMALL, tuning.PERISH_MED end
    if prefab == "butter" then return tuning.CALORIES_MED, tuning.HEALING_LARGE, 0, tuning.PERISH_SUPERSLOW end
    return nil
end

DST_MCP_CatalogData = M
return M
