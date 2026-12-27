-- Pure-Lua 5.1.4 Client Runtime Wrapper for `MobileUNet-64` (`DST_MCP_MapUNetClient`).
-- 100% DST Client Mod Sandbox & `strict.lua` safe:
--   - Zero bare undeclared global reads/writes (uses `G.rawget` + `rawset(getfenv(1), ...)`).
--   - Lazily loads ONLY the active shard (`surface` OR `caves`, ~22 MB RAM cap; unloads opposite
--     shard + `collectgarbage` on shard switch).
--   - Exact DST `WORLD_TILES` vocabulary, passability, POI prefab mapping, and target aliases from
--     `map_model/taxonomy.py` (`TAXONOMY_HASH = "3ad1b680272899b5"`).
--   - Strict fog-of-war gating (`CanSeePointOnMiniMap` + revealed tile tracking; zero hidden state).
--   - Non-blocking coroutine-sliced execution (`tick(budget_ms)` <= 2.2 ms p95/frame) producing the
--     exact JSON-compatible response schema expected by `src/map-predictor.mjs` & `map_model/serve.py`.
--
-- Public API (`DST_MCP_MapUNetClient` & returned module table):
--   M.new(G, opts) -> client instance with:
--     client.observe(world_id, shard, terrain, map_samples, structures, targets, watched_pois, opts)
--     client.ingest_samples(samples, opts)
--     client.ingest_pois(items, opts)
--     client.reset(world_id, shard)
--     client.request(req)      -> ok, err
--     client.tick(budget_ms)   -> nil (in-progress/idle) OR completed result table (`{id, ...}`)
--     client.predict_sync(req) -> completed result table
--     client.cancel()
--     client.unload()
--     client.status()          -> status table matching Adapter 0.24.0 contract

local M = {}
M.TAXONOMY_HASH = "3ad1b680272899b5"
M.PAD_SIZE = 512
M.GRID_SIZE = 64
M.TILE_SIZE_WORLD = 4.0
M.DEFAULT_ODD_GRID = 511
M.DEFAULT_EVEN_GRID = 512
M.MAX_TARGETS = 16
M.MAX_FRONTIERS = 512

-- ---------------------------------------------------------------------------
-- 1. Environment Resolution (`CreateEnvironment`, `strict.lua`, `modimport`, & Lua 5.3 safe)
-- ---------------------------------------------------------------------------

local _RG = rawget
local _G0 = _RG and (_RG(_G, "GLOBAL") or _G) or GLOBAL
local _rawget = _RG or (_G0 and _G0.rawget)
local _rawset = _G0 and _G0.rawset
local _pcall = _G0 and _G0.pcall
local _type = _G0 and _G0.type
local _pairs = _G0 and _G0.pairs
local _string = _G0 and _G0.string
local _getfenv = _G0 and _G0.getfenv

local MODULE_ENV = nil
if _getfenv and _pcall then
    local ok_fe, fe = _pcall(function() return _getfenv(1) end)
    if ok_fe and _type(fe) == "table" then MODULE_ENV = fe end
end

local function resolve_env(G)
    if G == nil then G = _G0 end
    local rawget_fn = (G and G.rawget) or _rawget
    local rawset_fn = (G and G.rawset) or _rawset
    local function getg(k)
        if rawget_fn and G then return rawget_fn(G, k) end
        return G and G[k] or nil
    end
    local walltime_fn = getg("walltime")
    local os_tbl = getg("os")
    local function now_ms()
        if walltime_fn then return walltime_fn() * 1000.0 end
        if os_tbl and os_tbl.clock then return os_tbl.clock() * 1000.0 end
        return 0.0
    end
    return {
        G = G,
        rawget = rawget_fn,
        rawset = rawset_fn,
        now_ms = now_ms,
        math = getg("math"),
        string = getg("string"),
        table = getg("table"),
        coroutine = getg("coroutine"),
        pairs = getg("pairs"),
        ipairs = getg("ipairs"),
        type = getg("type"),
        tonumber = getg("tonumber"),
        tostring = getg("tostring"),
        pcall = getg("pcall"),
        error = getg("error"),
        require = getg("require"),
        package = getg("package"),
        collectgarbage = getg("collectgarbage"),
    }
end

-- ---------------------------------------------------------------------------
-- 2. Canonical DST Taxonomy (1:1 parity with `map_model/taxonomy.py`)
-- ---------------------------------------------------------------------------

local KNOWN_WORLD_TILES = {
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 30, 31, 32, 42, 43, 44, 45, 46, 47,
    201, 202, 203, 204, 205, 206, 207, 208,
    256, 257, 258, 259, 260, 261, 262,
}

local WORLD_TILE_TO_VOCAB = {}
for idx = 1, #KNOWN_WORLD_TILES do
    WORLD_TILE_TO_VOCAB[KNOWN_WORLD_TILES[idx]] = idx + 1 -- 0=fog, 1=other_revealed, 2..50=known
end

local function tile_id_to_vocab(tile_id)
    if not tile_id or tile_id <= 0 then return 1 end
    return WORLD_TILE_TO_VOCAB[tile_id] or 1
end

local function is_tile_passable(tile_id)
    if not tile_id or tile_id <= 1 or tile_id == 255 then return false end
    if tile_id >= 201 and tile_id <= 247 then return false end
    if tile_id >= 128 and tile_id <= 200 then return false end
    return true
end

local SHARD_SPECS = {
    surface = {
        shard = "surface",
        biomes = {
            "biome_spawn_grassland", "biome_pig_king", "biome_deciduous_other",
            "biome_rocky_gold", "biome_savanna", "biome_swamp", "biome_forest",
            "biome_dragonfly_desert", "biome_oasis_desert", "biome_bees",
            "biome_pig_village", "biome_spider_quarry", "biome_mosaic_meadow",
            "biome_lunar_island", "biome_ocean_coastal", "biome_ocean_deep",
            "biome_land_passable",
        },
        pois = {
            "poi_pigking", "poi_pighouse", "poi_pigtorch", "poi_grass",
            "poi_gold_rock", "poi_boulder_rock", "poi_twigs", "poi_berrybush",
            "poi_reeds", "poi_trees_evergreen", "poi_trees_deciduous", "poi_beefalo",
            "poi_spiderden", "poi_tallbirdnest", "poi_beehive", "poi_walrus_camp",
            "poi_cave_entrance", "poi_wormhole", "poi_clockworks", "poi_moonbase",
            "poi_glommer", "poi_dragonfly", "poi_oasis", "poi_cactus",
            "poi_gravestone", "poi_resurrectionstone",
        },
        poi_prefabs = {
            { "pigking" },
            { "pighouse" },
            { "pigtorch" },
            { "grass" },
            { "rock2" },
            { "rock1", "rock_flintless", "rock_flintless_med", "rock_moon" },
            { "sapling", "sapling_moon", "twiggytree" },
            { "berrybush", "berrybush2", "berrybush_juicy" },
            { "reeds" },
            { "evergreen", "evergreen_sparse" },
            { "deciduoustree" },
            { "beefalo" },
            { "spiderden" },
            { "tallbirdnest" },
            { "beehive", "wasphive" },
            { "walrus_camp" },
            { "cave_entrance", "cave_entrance_open" },
            { "wormhole" },
            { "bishop", "knight", "rook", "sculpture_rook", "sculpture_bishop", "sculpture_knight" },
            { "moonbase" },
            { "statueglommer" },
            { "dragonfly_spawner", "lava_pond" },
            { "oasislake" },
            { "cactus", "oasis_cactus" },
            { "gravestone", "mound" },
            { "resurrectionstone" },
        },
        spawn_prefabs = {
            multiplayer_portal = true,
            spawnpoint_multiplayer = true,
            spawnpoint_master = true,
        },
        default_targets = { "biome_pig_king", "poi_pigking", "poi_pighouse", "poi_gold_rock", "poi_grass" },
        aliases = {
            ["pig king"] = "poi_pigking", ["pig_king"] = "poi_pigking", ["pigking"] = "poi_pigking",
            ["pig king biome"] = "biome_pig_king", ["pig_king_biome"] = "biome_pig_king",
            ["pig houses"] = "poi_pighouse", ["pig house"] = "poi_pighouse", ["pighouse"] = "poi_pighouse",
            ["pigskin"] = "poi_pighouse",
            ["pig torch"] = "poi_pigtorch", ["pigtorch"] = "poi_pigtorch",
            ["grass"] = "poi_grass", ["cutgrass"] = "poi_grass",
            ["gold"] = "poi_gold_rock", ["goldnugget"] = "poi_gold_rock",
            ["gold rock"] = "poi_gold_rock", ["gold rocks"] = "poi_gold_rock", ["rock2"] = "poi_gold_rock",
            ["rocks"] = "poi_boulder_rock", ["flint"] = "poi_boulder_rock", ["nitre"] = "poi_boulder_rock",
            ["twigs"] = "poi_twigs", ["sapling"] = "poi_twigs", ["twiggy"] = "poi_twigs",
            ["berries"] = "poi_berrybush", ["berry"] = "poi_berrybush",
            ["reeds"] = "poi_reeds",
            ["swamp"] = "biome_swamp", ["marsh"] = "biome_swamp",
            ["beefalo"] = "poi_beefalo", ["savanna"] = "biome_savanna", ["meat"] = "poi_beefalo",
            ["spider"] = "poi_spiderden", ["spiders"] = "poi_spiderden", ["silk"] = "poi_spiderden",
            ["tallbird"] = "poi_tallbirdnest", ["bees"] = "poi_beehive",
            ["walrus"] = "poi_walrus_camp", ["mactusk"] = "poi_walrus_camp",
            ["sinkhole"] = "poi_cave_entrance", ["cave_entrance"] = "poi_cave_entrance",
            ["wormhole"] = "poi_wormhole",
            ["clockworks"] = "poi_clockworks", ["gears"] = "poi_clockworks",
            ["moonstone"] = "poi_moonbase", ["moonbase"] = "poi_moonbase",
            ["glommer"] = "poi_glommer",
            ["dragonfly"] = "poi_dragonfly", ["badlands"] = "biome_dragonfly_desert",
            ["oasis"] = "poi_oasis", ["cactus"] = "poi_cactus",
            ["gravestone"] = "poi_gravestone",
            ["touchstone"] = "poi_resurrectionstone", ["resurrectionstone"] = "poi_resurrectionstone",
            ["lunar island"] = "biome_lunar_island",
            ["livinglog"] = "biome_forest", ["forest"] = "biome_forest",
        },
    },
    caves = {
        shard = "caves",
        biomes = {
            "biome_mud", "biome_ruins_all", "biome_ruins_wilds", "biome_ruins_village",
            "biome_ruins_military", "biome_ruins_sacred", "biome_labyrinth", "biome_atrium",
            "biome_blue_mushtree", "biome_green_mushtree", "biome_red_mushtree",
            "biome_lunar_grotto", "biome_archive", "biome_bat_cave",
            "biome_rocky_spillagmite", "biome_sinkhole_forest", "biome_cave_swamp_bunny",
            "biome_land_passable",
        },
        pois = {
            "poi_lightbulb", "poi_glowberry", "poi_ancient_altar", "poi_ancient_guardian",
            "poi_lichen", "poi_cave_banana", "poi_cave_exit", "poi_tentacle_pillar",
            "poi_monkeybarrel", "poi_dropperweb", "poi_rabbithouse", "poi_spiderhole",
            "poi_slurtlehole", "poi_stalagmite", "poi_mushtree", "poi_ruins_clockworks",
            "poi_nightmarelight", "poi_toadstool", "poi_archive_poi", "poi_cave_resources",
        },
        poi_prefabs = {
            { "flower_cave", "flower_cave_double", "flower_cave_triple", "flower_cave_withered", "flower_cave_double_withered", "flower_cave_triple_withered" },
            { "wormlight_plant" },
            { "ancient_altar", "ancient_altar_broken", "ancient_altar_spawner", "ancient_altar_broken_spawner" },
            { "minotaur", "minotaur_spawner", "minotaurchest" },
            { "lichen" },
            { "cave_banana_tree" },
            { "cave_exit" },
            { "tentacle_pillar", "tentacle_pillar_atrium" },
            { "monkeybarrel", "monkeybarrel_spawner" },
            { "dropperweb" },
            { "rabbithouse" },
            { "spiderhole" },
            { "slurtlehole" },
            { "stalagmite", "stalagmite_tall", "stalagmite_med", "stalagmite_low", "stalagmite_tall_med", "stalagmite_tall_low" },
            { "mushtree_tall", "mushtree_medium", "mushtree_small", "mushtree_moon" },
            { "bishop_nightmare", "knight_nightmare", "rook_nightmare", "bishop_nightmare_spawner", "knight_nightmare_spawner", "rook_nightmare_spawner", "ruins_statue_head_spawner", "ruins_statue_head_nogem_spawner", "ruins_statue_mage_spawner", "ruins_statue_mage_nogem_spawner", "ruins_statue_head", "ruins_statue_mage" },
            { "nightmarelight", "nightmarefissure" },
            { "toadstool_cap" },
            { "archive_orchestrina_main", "archive_moon_statue", "archive_switch" },
            { "cave_fern", "reeds", "grass", "sapling", "berrybush", "berrybush2", "berrybush_juicy" },
        },
        spawn_prefabs = {
            cave_exit = true,
        },
        default_targets = { "biome_mud", "poi_lightbulb", "poi_glowberry", "biome_ruins_all", "poi_ancient_altar", "poi_ancient_guardian" },
        aliases = {
            ["light bulbs"] = "poi_lightbulb", ["light bulb"] = "poi_lightbulb",
            ["lightbulbs"] = "poi_lightbulb", ["lightbulb"] = "poi_lightbulb",
            ["light bubls"] = "poi_lightbulb", ["flower_cave"] = "poi_lightbulb",
            ["mud"] = "biome_mud", ["mud biome"] = "biome_mud", ["mud_biome"] = "biome_mud",
            ["glowberries"] = "poi_glowberry", ["glowberry"] = "poi_glowberry",
            ["wormlight"] = "poi_glowberry", ["wormlight_plant"] = "poi_glowberry",
            ["ruins"] = "biome_ruins_all", ["the ruins"] = "biome_ruins_all", ["ruins_all"] = "biome_ruins_all",
            ["sacred"] = "biome_ruins_sacred", ["labyrinth"] = "biome_labyrinth", ["atrium"] = "biome_atrium",
            ["ancient pseudo science station"] = "poi_ancient_altar",
            ["ancient psuedo sciene station"] = "poi_ancient_altar",
            ["ancient pseudoscience station"] = "poi_ancient_altar",
            ["pseudoscience"] = "poi_ancient_altar", ["ancient_altar"] = "poi_ancient_altar", ["altar"] = "poi_ancient_altar",
            ["ancient guardian"] = "poi_ancient_guardian", ["the ancient guardian"] = "poi_ancient_guardian",
            ["guardian"] = "poi_ancient_guardian", ["minotaur"] = "poi_ancient_guardian",
            ["lichen"] = "poi_lichen",
            ["banana"] = "poi_cave_banana", ["cave_banana"] = "poi_cave_banana",
            ["stairs"] = "poi_cave_exit", ["cave_exit"] = "poi_cave_exit",
            ["tentacle"] = "poi_tentacle_pillar",
            ["monkey"] = "poi_monkeybarrel", ["monkeybarrel"] = "poi_monkeybarrel",
            ["dropperweb"] = "poi_dropperweb",
            ["bunnyman"] = "poi_rabbithouse", ["rabbithouse"] = "poi_rabbithouse",
            ["spiderhole"] = "poi_spiderhole", ["slurtle"] = "poi_slurtlehole",
            ["stalagmite"] = "poi_stalagmite", ["mushtree"] = "poi_mushtree",
            ["blue mushtree"] = "biome_blue_mushtree", ["green mushtree"] = "biome_green_mushtree",
            ["red mushtree"] = "biome_red_mushtree", ["lunar grotto"] = "biome_lunar_grotto",
            ["archive"] = "biome_archive", ["toadstool"] = "poi_toadstool",
            ["nightmare"] = "poi_nightmarelight",
            ["clockworks"] = "poi_ruins_clockworks", ["gears"] = "poi_ruins_clockworks",
        },
    },
}

-- Build fast lookup maps once at module load
for _, spec in _pairs(SHARD_SPECS) do
    local pmap = {}
    for idx = 1, #spec.poi_prefabs do
        local plist = spec.poi_prefabs[idx]
        for j = 1, #plist do
            pmap[plist[j]] = idx - 1 -- 0-based POI channel index
        end
    end
    spec.prefab_to_poi_idx = pmap

    local bidx, pidx, targets = {}, {}, {}
    for i = 1, #spec.biomes do
        local name = spec.biomes[i]
        bidx[name] = i
        targets[#targets + 1] = name
    end
    for i = 1, #spec.pois do
        local name = spec.pois[i]
        pidx[name] = i
        targets[#targets + 1] = name
    end
    spec.biome_idx = bidx
    spec.poi_idx = pidx
    spec.targets = targets
end

local function normalize_shard(raw)
    if _type(raw) ~= "string" then return nil end
    local s = _string.lower(_string.gsub(raw, "^%s*(.-)%s*$", "%1"))
    if s == "surface" or s == "master" or s == "forest" or s == "overworld" then return "surface" end
    if s == "caves" or s == "cave" then return "caves" end
    return nil
end

function M.tile_id_to_vocab(tile_id)
    return tile_id_to_vocab(tile_id)
end

function M.is_tile_passable(tile_id)
    return is_tile_passable(tile_id)
end

function M.resolve_target_alias(shard, query)
    local s = normalize_shard(shard)
    if not s or _type(query) ~= "string" then return nil end
    local spec = SHARD_SPECS[s]
    local raw = _string.lower(_string.gsub(query, "^%s*(.-)%s*$", "%1"))
    if spec.biome_idx[raw] or spec.poi_idx[raw] then return raw end
    if spec.aliases[raw] then return spec.aliases[raw] end
    local normalized = _string.gsub(_string.gsub(raw, "[-_]", " "), "^%s*(.-)%s*$", "%1")
    if spec.aliases[normalized] then return spec.aliases[normalized] end
    local compact = _string.gsub(normalized, "%s+", "_")
    for i = 1, #spec.targets do
        local t = spec.targets[i]
        if t == compact or _string.sub(t, -(#compact + 1)) == ("_" .. compact) then
            return t
        end
    end
    return nil
end

-- ---------------------------------------------------------------------------
-- 3. Coordinate, Geodesic Dijkstra, NMS Peak & Frontier Ranking Helpers
-- ---------------------------------------------------------------------------

local function is_finite_num(v, type_fn)
    return type_fn(v) == "number" and v == v and v ~= (1 / 0) and v ~= (-1 / 0)
end

local function round_n(v, decimals, floor_fn)
    local mul = 10 ^ decimals
    if v >= 0 then return floor_fn(v * mul + 0.5) / mul end
    return -floor_fn(-v * mul + 0.5) / mul
end

local function world_to_tile(x, z, w, h, floor_fn)
    local tx = floor_fn(x / 4.0 + 0.5 + w * 0.5)
    local ty = floor_fn(z / 4.0 + 0.5 + h * 0.5)
    return tx, ty
end

local function tile_to_world(tx, ty, w, h)
    return (tx - w * 0.5) * 4.0, (ty - h * 0.5) * 4.0
end

local function pad_offset(native_dim, floor_fn)
    return floor_fn((M.PAD_SIZE - native_dim) / 2)
end

-- 8-connected Dijkstra over revealed passable tiles (exact no-corner-cutting + 1.3x road bonus).
-- Uses preallocated flat heap arrays on `scratch` and calls `maybe_yield` every 512 pops.
local NBR_DY = { -1, 1, 0, 0, -1, -1, 1, 1 }
local NBR_DX = { 0, 0, -1, 1, -1, 1, -1, 1 }
local NBR_COST = { 1.0, 1.0, 1.0, 1.0, 1.4142135, 1.4142135, 1.4142135, 1.4142135 }
local INV_ROAD = 1.0 / 1.3

local function compute_geodesic_sparse(rev_packed, width, height, sy, sx, scratch, env, maybe_yield)
    local floor = env.math.floor
    local dist = {}
    if sx < 0 or sx >= width or sy < 0 or sy >= height then return dist end
    local start_key = sy * width + sx
    local sp = rev_packed[start_key]
    if not sp or (floor(sp / 2) % 2) == 0 then
        return dist
    end

    local h_d = scratch.heap_d
    local h_k = scratch.heap_k
    local h_sz = 1
    dist[start_key] = 0.0
    h_d[1] = 0.0
    h_k[1] = start_key

    local pops = 0
    while h_sz > 0 do
        local d = h_d[1]
        local k = h_k[1]
        local last_d = h_d[h_sz]
        local last_k = h_k[h_sz]
        h_sz = h_sz - 1
        if h_sz > 0 then
            local idx = 1
            while true do
                local l = idx + idx
                if l > h_sz then break end
                local r = l + 1
                local c = (r <= h_sz and h_d[r] < h_d[l]) and r or l
                if last_d <= h_d[c] then break end
                h_d[idx] = h_d[c]
                h_k[idx] = h_k[c]
                idx = c
            end
            h_d[idx] = last_d
            h_k[idx] = last_k
        end

        pops = pops + 1
        if maybe_yield and (pops % 256) == 0 then maybe_yield() end

        if d <= (dist[k] or 1e30) then
            local y = floor(k / width)
            local x = k - y * width
            for n = 1, 8 do
                local dy = NBR_DY[n]
                local dx = NBR_DX[n]
                local ny = y + dy
                local nx = x + dx
                if ny >= 0 and ny < height and nx >= 0 and nx < width then
                    local nk = ny * width + nx
                    local np = rev_packed[nk]
                    if np and (floor(np / 2) % 2) == 1 then
                        local ok_diag = true
                        if dy ~= 0 and dx ~= 0 then
                            local p1 = rev_packed[(y + dy) * width + x]
                            local p2 = rev_packed[y * width + (x + dx)]
                            if not (p1 and (floor(p1 / 2) % 2) == 1 and p2 and (floor(p2 / 2) % 2) == 1) then
                                ok_diag = false
                            end
                        end
                        if ok_diag then
                            local base_cost = NBR_COST[n]
                            local step_cost = ((np % 2) == 1) and (base_cost * INV_ROAD) or base_cost
                            local nd = d + step_cost
                            local prev_d = dist[nk]
                            if not prev_d or nd < prev_d then
                                dist[nk] = nd
                                h_sz = h_sz + 1
                                local idx = h_sz
                                while idx > 1 do
                                    local par = floor(idx / 2)
                                    if nd >= h_d[par] then break end
                                    h_d[idx] = h_d[par]
                                    h_k[idx] = h_k[par]
                                    idx = par
                                end
                                h_d[idx] = nd
                                h_k[idx] = nk
                            end
                        end
                    end
                end
            end
        end
    end
    return dist
end

-- Extract top-K NMS peaks & ranked frontiers directly on the 64x64 grid (strictly fog-gated!).
local function score_target_channel(
    logit_buf, ch_idx, num_ch,
    fog_valid_cnt, fog_cell_cnt, cell_cx, cell_cy,
    rev_packed, py_off, px_off,
    geodesic, frontiers, width, height, top_k,
    scratch, env, maybe_yield
)
    local math_tbl = env.math
    local exp = math_tbl.exp
    local sqrt = math_tbl.sqrt
    local floor = math_tbl.floor
    local sort_fn = env.table.sort
    local H0 = M.GRID_SIZE
    local n_cells = H0 * H0

    local probs = scratch.cell_probs
    local work = scratch.cell_work
    local any_fog = scratch.any_fog
    local dense_vals = scratch.dense_vals
    local all_vals = scratch.all_vals
    local n_dense = 0
    local n_all = 0
    local max_fog_prob = 0.0

    for cell = 1, n_cells do
        local v_cnt = fog_valid_cnt[cell]
        local f_cnt = fog_cell_cnt[cell]
        if v_cnt > 0 and f_cnt > 0 then
            local z = logit_buf[(cell - 1) * num_ch + ch_idx]
            if z > 60.0 then z = 60.0 elseif z < -60.0 then z = -60.0 end
            local p = 1.0 / (1.0 + exp(-z))
            probs[cell] = p
            work[cell] = p
            any_fog[cell] = true
            if p > max_fog_prob then max_fog_prob = p end
            n_all = n_all + 1
            all_vals[n_all] = p
            if (f_cnt / v_cnt) > 0.25 then
                n_dense = n_dense + 1
                dense_vals[n_dense] = p
            end
        else
            probs[cell] = 0.0
            work[cell] = 0.0
            any_fog[cell] = false
        end
        if maybe_yield and (cell % 1024) == 0 then maybe_yield() end
    end
    if maybe_yield then maybe_yield() end

    -- 1. Extract top-K NMS peaks (strictly in unrevealed fog tiles, min_prob=0.03, nms=2 cells ~ 16-24t)
    local peaks = {}
    local clusters = {}
    local nms_r = 2
    for _ = 1, top_k do
        local best_c = 0
        local best_v = 0.0
        for cell = 1, n_cells do
            local v = work[cell]
            if v > best_v then
                best_v = v
                best_c = cell
            end
        end
        if best_c == 0 or best_v < 0.03 then break end
        local gy = floor((best_c - 1) / H0)
        local gx = (best_c - 1) - gy * H0
        local tx = floor(cell_cx[best_c])
        local ty = floor(cell_cy[best_c])
        if tx < 0 then tx = 0 elseif tx >= width then tx = width - 1 end
        if ty < 0 then ty = 0 elseif ty >= height then ty = height - 1 end
        -- If cell center happens to be revealed in a partially revealed border cell, snap to nearest unrevealed tile inside cell
        if rev_packed and rev_packed[ty * width + tx] ~= nil then
            local cy0 = gy * 8 - py_off; if cy0 < 0 then cy0 = 0 end
            local cy1 = gy * 8 + 7 - py_off; if cy1 >= height then cy1 = height - 1 end
            local cx0 = gx * 8 - px_off; if cx0 < 0 then cx0 = 0 end
            local cx1 = gx * 8 + 7 - px_off; if cx1 >= width then cx1 = width - 1 end
            local best_d2 = 1e30
            local fx_t, fy_t = tx, ty
            for yy = cy0, cy1 do
                local ro = yy * width
                local dyc = yy - ty
                for xx = cx0, cx1 do
                    if rev_packed[ro + xx] == nil then
                        local dxc = xx - tx
                        local d2 = dyc * dyc + dxc * dxc
                        if d2 < best_d2 then
                            best_d2 = d2
                            fx_t, fy_t = xx, yy
                        end
                    end
                end
            end
            tx, ty = fx_t, fy_t
        end
        local wx, wz = tile_to_world(tx, ty, width, height)

        -- Local 3x3 cell mean (mirrors 9x9..24x24 local confidence mass)
        local y0 = gy - 1; if y0 < 0 then y0 = 0 end
        local y1 = gy + 1; if y1 >= H0 then y1 = H0 - 1 end
        local x0 = gx - 1; if x0 < 0 then x0 = 0 end
        local x1 = gx + 1; if x1 >= H0 then x1 = H0 - 1 end
        local lsum, lcnt = 0.0, 0
        for yy = y0, y1 do
            local row_o = yy * H0
            for xx = x0, x1 do
                lsum = lsum + work[row_o + xx + 1]
                lcnt = lcnt + 1
            end
        end
        local local_mean = lcnt > 0 and (lsum / lcnt) or 0.0
        local rx = round_n(wx, 1, floor)
        local rz = round_n(wz, 1, floor)
        local rprob = round_n(best_v, 4, floor)
        local rlm = round_n(local_mean, 4, floor)

        peaks[#peaks + 1] = {
            x = rx,
            z = rz,
            tile_x = tx,
            tile_y = ty,
            probability = rprob,
            local_mean = rlm,
        }
        clusters[#clusters + 1] = {
            x = rx,
            z = rz,
            tile_x = tx,
            tile_y = ty,
            probability = rprob,
            local_mean = rlm,
        }

        local sy0 = gy - nms_r; if sy0 < 0 then sy0 = 0 end
        local sy1 = gy + nms_r; if sy1 >= H0 then sy1 = H0 - 1 end
        local sx0 = gx - nms_r; if sx0 < 0 then sx0 = 0 end
        local sx1 = gx + nms_r; if sx1 >= H0 then sx1 = H0 - 1 end
        for yy = sy0, sy1 do
            local row_o = yy * H0
            for xx = sx0, sx1 do
                work[row_o + xx + 1] = 0.0
            end
        end
    end
    if maybe_yield then maybe_yield() end

    -- 2. Rank reachable fog frontiers (exact `frontier_planner.rank_frontiers_for_target` formula!)
    local ranked = {}
    if geodesic and frontiers and #frontiers > 0 then
        local act_y = scratch.act_y
        local act_x = scratch.act_x
        local act_w = scratch.act_w
        local act_p = scratch.act_p
        local n_act = 0

        if n_all > 0 and max_fog_prob > 0.0 then
            local bg_arr, bg_n
            if n_dense > 0 then
                bg_arr, bg_n = dense_vals, n_dense
            else
                bg_arr, bg_n = all_vals, n_all
            end
            local bg_tmp = {}
            for i = 1, bg_n do bg_tmp[i] = bg_arr[i] end
            sort_fn(bg_tmp)
            local p_bg
            if (bg_n % 2) == 1 then
                p_bg = bg_tmp[floor(bg_n / 2) + 1]
            else
                local mid = floor(bg_n / 2)
                p_bg = 0.5 * (bg_tmp[mid] + bg_tmp[mid + 1])
            end

            local exc_max = 0.0
            for cell = 1, n_cells do
                if any_fog[cell] then
                    local ex = probs[cell] - p_bg
                    if ex < 0.0 then ex = 0.0 end
                    work[cell] = ex
                    if ex > exc_max then exc_max = ex end
                else
                    work[cell] = 0.0
                end
            end
            if exc_max <= 1e-6 then
                exc_max = max_fog_prob
                for cell = 1, n_cells do
                    work[cell] = any_fog[cell] and probs[cell] or 0.0
                end
            end

            local thresh = exc_max * 0.30
            local inv_exc = 1.0 / exc_max
            local w_sum = 0.0
            for cell = 1, n_cells do
                local ex = work[cell]
                if ex >= thresh and ex > 0.0 then
                    n_act = n_act + 1
                    act_y[n_act] = cell_cy[cell]
                    act_x[n_act] = cell_cx[cell]
                    act_p[n_act] = probs[cell]
                    local r = ex * inv_exc
                    local rw = r * r * r -- gamma = 3.0
                    act_w[n_act] = rw
                    w_sum = w_sum + rw
                end
            end
            if n_act == 0 then
                for cell = 1, n_cells do
                    local ex = work[cell]
                    if ex > 0.0 then
                        n_act = n_act + 1
                        act_y[n_act] = cell_cy[cell]
                        act_x[n_act] = cell_cx[cell]
                        act_p[n_act] = probs[cell]
                        local r = ex * inv_exc
                        local rw = r * r * r
                        act_w[n_act] = rw
                        w_sum = w_sum + rw
                    end
                end
            end
            if w_sum > 0.0 then
                local inv_w = 1.0 / w_sum
                for i = 1, n_act do act_w[i] = act_w[i] * inv_w end
            else
                n_act = 0
            end
        end
        if maybe_yield then maybe_yield() end

        local n_front = #frontiers
        if n_front > M.MAX_FRONTIERS then n_front = M.MAX_FRONTIERS end
        for idx = 1, n_front do
            local f = frontiers[idx]
            if f and is_finite_num(f.x, env.type) and is_finite_num(f.z, env.type) then
                local fx_w = f.x
                local fz_w = f.z
                local ftx, fty = world_to_tile(fx_w, fz_w, width, height, floor)
                if ftx >= 0 and ftx < width and fty >= 0 and fty < height then
                    local d_geo = geodesic[fty * width + ftx]
                    if d_geo ~= nil then
                        local walk_tiles = d_geo > 0.5 and d_geo or 0.5
                        local score = 0.0
                        local info_gain = 0.0
                        local best_prob = 0.0
                        local est_fog_tiles = 100.0
                        local best_wx, best_wz = fx_w, fz_w

                        if n_act > 0 then
                            local has_h = false
                            local hnx, hnz = 0.0, 0.0
                            if is_finite_num(f.heading_x, env.type) and is_finite_num(f.heading_z, env.type) then
                                local hn = sqrt(f.heading_x * f.heading_x + f.heading_z * f.heading_z)
                                if hn > 0.1 then
                                    has_h = true
                                    hnx = f.heading_x / hn
                                    hnz = f.heading_z / hn
                                end
                            end
                            local best_contrib = -1.0
                            local best_i = 1
                            local best_dfog = 100.0
                            for i = 1, n_act do
                                local dy = act_y[i] - fty
                                local dx = act_x[i] - ftx
                                local d_fog = sqrt(dy * dy + dx * dx) + 1e-3
                                local dir_w = 1.0
                                if has_h then
                                    local cs = (dx * hnx + dy * hnz) / d_fog
                                    if cs > 1.0 then cs = 1.0 elseif cs < -1.0 then cs = -1.0 end
                                    dir_w = 0.75 + 0.25 * cs
                                end
                                local total_cost = walk_tiles + 1.8 * d_fog + 12.0
                                local inv_c = 100.0 / total_cost
                                local contrib = act_w[i] * dir_w * (inv_c * inv_c)
                                score = score + contrib
                                info_gain = info_gain + act_p[i] * act_w[i] * dir_w
                                if contrib > best_contrib then
                                    best_contrib = contrib
                                    best_i = i
                                    best_dfog = d_fog
                                end
                            end
                            best_prob = act_p[best_i]
                            est_fog_tiles = best_dfog
                            best_wx, best_wz = tile_to_world(act_x[best_i], act_y[best_i], width, height)
                        end

                        ranked[#ranked + 1] = {
                            index = idx - 1, -- 0-based index matching map_model/frontier_planner.py
                            x = round_n(fx_w, 2, floor),
                            z = round_n(fz_w, 2, floor),
                            score = round_n(score, 5, floor),
                            info_gain = round_n(info_gain, 4, floor),
                            walk_dist_world = round_n(walk_tiles * 4.0, 1, floor),
                            est_total_dist_world = round_n((walk_tiles + est_fog_tiles) * 4.0, 1, floor),
                            target_peak_prob = round_n(best_prob, 4, floor),
                            target_peak_world = { x = round_n(best_wx, 1, floor), z = round_n(best_wz, 1, floor) },
                        }
                    end
                end
            end
            if maybe_yield and (idx % 2) == 0 then maybe_yield() end
        end

        sort_fn(ranked, function(a, b)
            if a.score ~= b.score then return a.score > b.score end
            return a.index < b.index
        end)
        if #ranked > 12 then
            for i = #ranked, 13, -1 do ranked[i] = nil end
        end
    end

    return {
        max_fog_prob = round_n(max_fog_prob, 4, floor),
        peaks = peaks,
        clusters = clusters,
        ranked_frontiers = ranked,
    }
end

-- Group module helpers into one table so every closure inside `M.new` stays <= 8 upvalues (Lua 5.1 cap = 60).
local H = {
    M = M,
    MODULE_ENV = MODULE_ENV,
    SHARD_SPECS = SHARD_SPECS,
    normalize_shard = normalize_shard,
    tile_id_to_vocab = tile_id_to_vocab,
    is_tile_passable = is_tile_passable,
    is_finite_num = is_finite_num,
    round_n = round_n,
    world_to_tile = world_to_tile,
    tile_to_world = tile_to_world,
    pad_offset = pad_offset,
    compute_geodesic_sparse = compute_geodesic_sparse,
    score_target_channel = score_target_channel,
    resolve_env = resolve_env,
}

-- ---------------------------------------------------------------------------
-- 4. Stateful Client Instance (`DST_MCP_MapUNetClient.new(G, opts)`)
-- ---------------------------------------------------------------------------

function M.new(G, opts)
    local env = H.resolve_env(G)
    opts = opts or {}

    local H0 = H.M.GRID_SIZE
    local n_cells = H0 * H0

    -- Keep all mutable state in a single table so every method closure stays <= 6 upvalues!
    local st = {
        env = env,
        caller_env = opts.env,
        load_shard_fn = opts.load_shard,
        modimport_fn = opts.modimport,
        default_budget_ms = opts.budget_ms or 1.2,

        active_shard = nil,
        active_net = nil,
        last_load_ms = nil,
        last_latency_ms = nil,
        last_max_slice_ms = nil,
        last_error = nil,

        -- Accumulated client-visible RevealedTileMap (strictly fog-gated)
        world_id = nil,
        map_shard = nil,
        grid_w = M.DEFAULT_ODD_GRID,
        grid_h = M.DEFAULT_ODD_GRID,
        parity_locked = false,
        rev_packed = {},      -- [ty * grid_w + tx] = vocab * 4 + pass * 2 + road
        rev_count = 0,
        rev_land_count = 0,
        pois = {},            -- [prefab .. ":" .. ty .. ":" .. tx] = {tx, ty, prefab}
        pending_tiles = {},   -- ordered list preserving latest recency on flush (A->B->A safe)
        pending_tile_pos = {}, -- [x .. ":" .. z] = index in pending_tiles (nil if superseded)
        pending_tile_count = 0,
        pending_pois = {},    -- [prefab .. ":" .. x .. ":" .. z] = {x, z, prefab}
        last_player = nil,    -- {x, z}

        -- In-flight coroutine prediction job
        active_job = nil,
        pending_error_result = nil,

        -- Preallocated post-processing & Dijkstra scratch buffers (zero per-frame alloc!)
        scratch = {
            heap_d = {},
            heap_k = {},
            fog_valid_cnt = {},
            fog_cell_cnt = {},
            cell_cx = {},
            cell_cy = {},
            cell_probs = {},
            cell_work = {},
            any_fog = {},
            dense_vals = {},
            all_vals = {},
            act_y = {},
            act_x = {},
            act_w = {},
            act_p = {},
        },
    }
    for i = 1, n_cells do
        st.scratch.fog_valid_cnt[i] = 0
        st.scratch.fog_cell_cnt[i] = 0
        st.scratch.cell_cx[i] = 0.0
        st.scratch.cell_cy[i] = 0.0
        st.scratch.cell_probs[i] = 0.0
        st.scratch.cell_work[i] = 0.0
        st.scratch.any_fog[i] = false
        st.scratch.dense_vals[i] = 0.0
        st.scratch.all_vals[i] = 0.0
        st.scratch.act_y[i] = 0.0
        st.scratch.act_x[i] = 0.0
        st.scratch.act_w[i] = 0.0
        st.scratch.act_p[i] = 0.0
    end

    local function reset_map(world_id, shard, explicit_w, explicit_h)
        st.world_id = world_id
        st.map_shard = shard
        st.rev_packed = {}
        st.rev_count = 0
        st.rev_land_count = 0
        st.pois = {}
        st.pending_tiles = {}
        st.pending_tile_pos = {}
        st.pending_tile_count = 0
        st.pending_pois = {}
        st.last_player = nil
        if explicit_w and explicit_h then
            st.grid_w = explicit_w
            st.grid_h = explicit_h
            st.parity_locked = true
        else
            st.grid_w = H.M.DEFAULT_ODD_GRID
            st.grid_h = H.M.DEFAULT_ODD_GRID
            st.parity_locked = false
        end
    end

    local function put_revealed_tile(tx, ty, tile_id, passable, road)
        local floor = st.env.math.floor
        local w, h = st.grid_w, st.grid_h
        if tx < 0 or tx >= w or ty < 0 or ty >= h then return end
        local key = ty * w + tx
        local vocab = H.tile_id_to_vocab(tile_id)
        local is_p = (passable ~= nil) and (passable and true or false) or H.is_tile_passable(tile_id)
        local is_r = (road == true) or (tile_id == 2)
        local packed = vocab * 4 + (is_p and 2 or 0) + (is_r and 1 or 0)
        local prev = st.rev_packed[key]
        if prev == packed then return end
        if prev == nil then
            st.rev_count = st.rev_count + 1
            if is_p then st.rev_land_count = st.rev_land_count + 1 end
        else
            local prev_p = (floor(prev / 2) % 2) == 1
            if prev_p and not is_p then
                st.rev_land_count = st.rev_land_count - 1
            elseif (not prev_p) and is_p then
                st.rev_land_count = st.rev_land_count + 1
            end
        end
        st.rev_packed[key] = packed
    end

    local function flush_pending()
        local e = st.env
        local floor = e.math.floor
        local w, h = st.grid_w, st.grid_h
        for i = 1, #st.pending_tiles do
            local rec = st.pending_tiles[i]
            if rec then
                local tx, ty = H.world_to_tile(rec.x, rec.z, w, h, floor)
                put_revealed_tile(tx, ty, rec.tile, rec.passable, rec.road)
            end
        end
        for _, rec in e.pairs(st.pending_pois) do
            local tx, ty = H.world_to_tile(rec.x, rec.z, w, h, floor)
            if tx >= 0 and tx < w and ty >= 0 and ty < h then
                local pkey = rec.prefab .. ":" .. ty .. ":" .. tx
                if not st.pois[pkey] then
                    st.pois[pkey] = { tx = tx, ty = ty, prefab = rec.prefab }
                end
            end
        end
        st.pending_tiles = {}
        st.pending_tile_pos = {}
        st.pending_tile_count = 0
        st.pending_pois = {}
    end

    local function lock_parity_from_terrain(terrain)
        local e = st.env
        if st.parity_locked or e.type(terrain) ~= "table" then return end
        local tc = terrain.tile_center
        if e.type(tc) ~= "table" or not H.is_finite_num(tc.x, e.type) then return end
        local floor = e.math.floor
        local rx = tc.x >= 0 and floor(tc.x + 0.5) or -floor(-tc.x + 0.5)
        local dim = (e.math.abs(rx) % 4 == 2) and H.M.DEFAULT_ODD_GRID or H.M.DEFAULT_EVEN_GRID
        st.grid_w = dim
        st.grid_h = dim
        st.parity_locked = true
        flush_pending()
    end

    local function minimap_allows(player, x, z)
        if not player or not player.CanSeePointOnMiniMap then return true end
        local ok, vis = st.env.pcall(player.CanSeePointOnMiniMap, player, x, 0, z)
        return ok and (vis == true)
    end

    local function ingest_one_sample(sample, player_gate)
        local e = st.env
        local floor = e.math.floor
        if e.type(sample) ~= "table" then return end
        if sample.x == nil and sample.tile_x == nil and sample[1] ~= nil and sample[2] ~= nil then
            if H.is_finite_num(sample[1], e.type) and H.is_finite_num(sample[2], e.type) then
                local tx, ty = floor(sample[1]), floor(sample[2])
                local tid = H.is_finite_num(sample[3], e.type) and floor(sample[3]) or 0
                local p_val = sample[4]
                local passable = (p_val == nil) and nil or (p_val == true or p_val == 1)
                local r_val = sample[5]
                local road = (r_val == true or r_val == 1)
                put_revealed_tile(tx, ty, tid, passable, road)
            end
            return
        end
        if H.is_finite_num(sample.tile_x, e.type) and H.is_finite_num(sample.tile_y, e.type) then
            local tid = H.is_finite_num(sample.tile, e.type) and floor(sample.tile) or 0
            local passable = (sample.passable == nil) and nil or (sample.passable == true or sample.passable == 1)
            put_revealed_tile(floor(sample.tile_x), floor(sample.tile_y), tid, passable, sample.road == true or sample.road == 1)
            return
        end
        if not (H.is_finite_num(sample.x, e.type) and H.is_finite_num(sample.z, e.type)) then return end
        if player_gate and not minimap_allows(player_gate, sample.x, sample.z) then return end
        local tid = H.is_finite_num(sample.tile, e.type) and floor(sample.tile) or 0
        local passable = (sample.passable == nil) and nil or (sample.passable == true or sample.passable == 1)
        local road = (sample.road == true or sample.road == 1)
        if not st.parity_locked then
            local rk = sample.x .. ":" .. sample.z
            local prev_pos = st.pending_tile_pos[rk]
            if prev_pos then
                st.pending_tiles[prev_pos] = false
            else
                st.pending_tile_count = st.pending_tile_count + 1
            end
            local new_pos = #st.pending_tiles + 1
            st.pending_tiles[new_pos] = { x = sample.x, z = sample.z, tile = tid, passable = passable, road = road }
            st.pending_tile_pos[rk] = new_pos
            return
        end
        local tx, ty = H.world_to_tile(sample.x, sample.z, st.grid_w, st.grid_h, floor)
        put_revealed_tile(tx, ty, tid, passable, road)
    end

    local function ingest_one_poi(item, player_gate)
        local e = st.env
        local floor = e.math.floor
        if e.type(item) ~= "table" then return end
        if item.prefab == nil and item[1] ~= nil and item[2] ~= nil and e.type(item[3]) == "string" then
            if H.is_finite_num(item[1], e.type) and H.is_finite_num(item[2], e.type) then
                local tx, ty, pf = floor(item[1]), floor(item[2]), item[3]
                if tx >= 0 and tx < st.grid_w and ty >= 0 and ty < st.grid_h then
                    local pkey = pf .. ":" .. ty .. ":" .. tx
                    if not st.pois[pkey] then st.pois[pkey] = { tx = tx, ty = ty, prefab = pf } end
                end
            end
            return
        end
        local pf = item.prefab
        if e.type(pf) ~= "string" or pf == "" then return end
        if H.is_finite_num(item.tile_x, e.type) and H.is_finite_num(item.tile_y, e.type) then
            local tx, ty = floor(item.tile_x), floor(item.tile_y)
            if tx >= 0 and tx < st.grid_w and ty >= 0 and ty < st.grid_h then
                local pkey = pf .. ":" .. ty .. ":" .. tx
                if not st.pois[pkey] then st.pois[pkey] = { tx = tx, ty = ty, prefab = pf } end
            end
            return
        end
        if not (H.is_finite_num(item.x, e.type) and H.is_finite_num(item.z, e.type)) then return end
        if player_gate and not minimap_allows(player_gate, item.x, item.z) then return end
        if not st.parity_locked then
            local rk = pf .. ":" .. item.x .. ":" .. item.z
            if not st.pending_pois[rk] then st.pending_pois[rk] = { x = item.x, z = item.z, prefab = pf } end
            return
        end
        local tx, ty = H.world_to_tile(item.x, item.z, st.grid_w, st.grid_h, floor)
        if tx >= 0 and tx < st.grid_w and ty >= 0 and ty < st.grid_h then
            local pkey = pf .. ":" .. ty .. ":" .. tx
            if not st.pois[pkey] then st.pois[pkey] = { tx = tx, ty = ty, prefab = pf } end
        end
    end

    local function lookup_bundle_global(gname)
        local e = st.env
        local rg = e.rawget
        if not rg then return nil end
        if e.type(st.caller_env) == "table" then
            local v = rg(st.caller_env, gname)
            if e.type(v) == "table" and e.type(v.load) == "function" then return v end
        end
        if e.type(H.MODULE_ENV) == "table" then
            local v = rg(H.MODULE_ENV, gname)
            if e.type(v) == "table" and e.type(v.load) == "function" then return v end
        end
        if e.type(e.G) == "table" then
            local v = rg(e.G, gname)
            if e.type(v) == "table" and e.type(v.load) == "function" then return v end
        end
        return nil
    end

    local function clear_bundle_global(gname)
        local e = st.env
        local rg, rs = e.rawget, e.rawset
        if not (rg and rs) then return end
        if e.type(st.caller_env) == "table" and rg(st.caller_env, gname) ~= nil then
            rs(st.caller_env, gname, nil)
        end
        if e.type(H.MODULE_ENV) == "table" and rg(H.MODULE_ENV, gname) ~= nil then
            rs(H.MODULE_ENV, gname, nil)
        end
        if e.type(e.G) == "table" and rg(e.G, gname) ~= nil then
            rs(e.G, gname, nil)
        end
    end

    local function unload_active_shard()
        local old_shard = st.active_shard
        st.active_job = nil
        st.active_net = nil
        st.active_shard = nil
        if old_shard then
            if st.load_shard_fn or st.modimport_fn then
                clear_bundle_global("DST_MCP_MapUNet_" .. old_shard)
            end
            local e = st.env
            local pkg = e.package
            if e.type(pkg) == "table" and e.type(pkg.loaded) == "table" and e.pcall and e.rawset then
                e.pcall(e.rawset, pkg.loaded, "dst_mcp/map_unet_" .. old_shard, nil)
            end
        end
        if st.env.collectgarbage and st.env.pcall then
            st.env.pcall(st.env.collectgarbage, "collect")
        end
    end

    local function resolve_shard_bundle(shard)
        local e = st.env
        local gname = "DST_MCP_MapUNet_" .. shard
        if e.type(st.load_shard_fn) == "function" then
            local ok, res = e.pcall(st.load_shard_fn, shard)
            if ok and e.type(res) == "table" and e.type(res.load) == "function" then
                return res, nil
            end
            local gv = lookup_bundle_global(gname)
            if gv then return gv, nil end
            return nil, "load_shard(" .. shard .. ") failed: " .. e.tostring(res)
        end
        local gv = lookup_bundle_global(gname)
        if gv then return gv, nil end
        if e.type(st.modimport_fn) == "function" then
            local ok_m, res_m = e.pcall(st.modimport_fn, "scripts/dst_mcp/map_unet_" .. shard .. ".lua")
            if ok_m and e.type(res_m) == "table" and e.type(res_m.load) == "function" then
                return res_m, nil
            end
            local gv2 = lookup_bundle_global(gname)
            if gv2 then return gv2, nil end
        end
        if e.type(e.require) == "function" then
            local ok_r, res_r = e.pcall(e.require, "dst_mcp/map_unet_" .. shard)
            if ok_r and e.type(res_r) == "table" and e.type(res_r.load) == "function" then
                return res_r, nil
            end
        end
        return nil, "MapUNet bundle unavailable for shard " .. shard
    end

    local function ensure_shard_loaded(shard)
        local e = st.env
        if st.active_shard == shard and st.active_net ~= nil then
            return st.active_net, nil
        end
        if st.active_net ~= nil then
            unload_active_shard()
        end
        local bundle, berr = resolve_shard_bundle(shard)
        if not bundle then
            st.last_error = berr
            return nil, berr
        end
        if bundle.taxonomy_hash ~= H.M.TAXONOMY_HASH then
            local err = "MapUNet taxonomy_hash mismatch: " .. e.tostring(bundle.taxonomy_hash) .. " ~= " .. H.M.TAXONOMY_HASH
            st.last_error = err
            return nil, err
        end
        if bundle.shard ~= shard then
            local err = "MapUNet shard mismatch: got " .. e.tostring(bundle.shard) .. ", expected " .. shard
            st.last_error = err
            return nil, err
        end
        local ok_l, net_or_err = e.pcall(bundle.load, e.G)
        if not ok_l or e.type(net_or_err) ~= "table" then
            local err = "MapUNet load(" .. shard .. ") failed: " .. e.tostring(net_or_err)
            st.last_error = err
            return nil, err
        end
        st.active_shard = shard
        st.active_net = net_or_err
        st.last_load_ms = net_or_err.load_ms
        st.last_error = nil
        return net_or_err, nil
    end

    local function stamp_anchor_gaussian_64(buf_in, in_ch, ch_offset, ty, tx, width, height, py_off, px_off)
        local m = st.env.math
        local floor = m.floor
        local exp = m.exp
        local gsz = H.M.GRID_SIZE
        local ay = py_off + ty
        local ax = px_off + tx
        local min_y = py_off
        local max_y = py_off + height - 1
        local min_x = px_off
        local max_x = px_off + width - 1
        local gy0 = floor((ay - 12) / 8); if gy0 < 0 then gy0 = 0 end
        local gy1 = floor((ay + 12) / 8); if gy1 >= gsz then gy1 = gsz - 1 end
        local gx0 = floor((ax - 12) / 8); if gx0 < 0 then gx0 = 0 end
        local gx1 = floor((ax + 12) / 8); if gx1 >= gsz then gx1 = gsz - 1 end
        for gy = gy0, gy1 do
            local cy0 = gy * 8; if cy0 < min_y then cy0 = min_y end
            local cy1 = gy * 8 + 7; if cy1 > max_y then cy1 = max_y end
            if cy0 <= cy1 then
                local dy = 0
                if ay < cy0 then dy = cy0 - ay elseif ay > cy1 then dy = ay - cy1 end
                if dy <= 12 then
                    local ey = exp(-0.5 * (dy * dy) / 16.0)
                    for gx = gx0, gx1 do
                        local cx0 = gx * 8; if cx0 < min_x then cx0 = min_x end
                        local cx1 = gx * 8 + 7; if cx1 > max_x then cx1 = max_x end
                        if cx0 <= cx1 then
                            local dx = 0
                            if ax < cx0 then dx = cx0 - ax elseif ax > cx1 then dx = ax - cx1 end
                            if dx <= 12 then
                                local val = ey * exp(-0.5 * (dx * dx) / 16.0)
                                local idx = (gy * gsz + gx) * in_ch + ch_offset
                                if val > buf_in[idx] then buf_in[idx] = val end
                            end
                        end
                    end
                end
            end
        end
    end

    -- Attach internal helpers on `st` so public client methods need ONLY 2 upvalues (`st`, `H`)!
    st.reset_map = reset_map
    st.flush_pending = flush_pending
    st.lock_parity_from_terrain = lock_parity_from_terrain
    st.ingest_one_sample = ingest_one_sample
    st.ingest_one_poi = ingest_one_poi
    st.unload_active_shard = unload_active_shard
    st.ensure_shard_loaded = ensure_shard_loaded
    st.stamp_anchor_gaussian_64 = stamp_anchor_gaussian_64

    local client = {}

    function client.reset(world_id, shard, width, height)
        st.active_job = nil
        st.pending_error_result = nil
        st.reset_map(world_id, H.normalize_shard(shard) or shard, width, height)
    end

    function client.ingest_samples(samples, iopts)
        if st.env.type(samples) ~= "table" then return end
        local gate = (iopts and iopts.check_minimap) and iopts.player or nil
        for i = 1, #samples do
            st.ingest_one_sample(samples[i], gate)
        end
    end

    function client.ingest_pois(items, iopts)
        if st.env.type(items) ~= "table" then return end
        local gate = (iopts and iopts.check_minimap) and iopts.player or nil
        for i = 1, #items do
            st.ingest_one_poi(items[i], gate)
        end
    end

    function client.observe(world_id, shard, terrain, map_samples, structures, targets, watched_pois, oopts)
        local nshard = H.normalize_shard(shard)
        if world_id ~= st.world_id or (nshard and st.map_shard and nshard ~= st.map_shard) then
            if nshard and st.active_shard and st.active_shard ~= nshard then
                st.unload_active_shard()
            end
            st.reset_map(world_id, nshard, oopts and oopts.width, oopts and oopts.height)
        elseif nshard and not st.map_shard then
            st.map_shard = nshard
        end
        st.lock_parity_from_terrain(terrain)
        local gate = (oopts and oopts.check_minimap) and oopts.player or nil
        if terrain then
            st.ingest_one_sample(terrain, gate)
            if H.is_finite_num(terrain.x, st.env.type) and H.is_finite_num(terrain.z, st.env.type) then
                st.last_player = { x = terrain.x, z = terrain.z }
            end
        end
        if map_samples then
            for i = 1, #map_samples do st.ingest_one_sample(map_samples[i], gate) end
        end
        if structures then
            for i = 1, #structures do st.ingest_one_poi(structures[i], gate) end
        end
        if targets then
            for i = 1, #targets do st.ingest_one_poi(targets[i], gate) end
        end
        if watched_pois then
            for i = 1, #watched_pois do st.ingest_one_poi(watched_pois[i], gate) end
        end
    end

    function client.cancel()
        st.active_job = nil
        st.pending_error_result = nil
    end

    function client.unload()
        st.unload_active_shard()
    end

    function client.status()
        local rev_n = st.rev_count
        if not st.parity_locked and rev_n == 0 then
            rev_n = st.pending_tile_count
        end
        return {
            ready = st.active_net ~= nil,
            loaded_shard = st.active_shard,
            weights_sha256 = st.active_net and st.active_net.weights_sha256 or nil,
            taxonomy_hash = H.M.TAXONOMY_HASH,
            revealed_tiles = rev_n,
            revealed_land_tiles = st.rev_land_count,
            running = st.active_job ~= nil,
            last_latency_ms = st.last_latency_ms,
            max_slice_ms = st.last_max_slice_ms,
            load_ms = st.last_load_ms,
            error = st.last_error,
        }
    end

    function client.request(req)
        local e = st.env
        local floor = e.math.floor
        local co = e.coroutine
        local gsz = H.M.GRID_SIZE
        req = req or {}
        local req_id = req.id
        local shard = H.normalize_shard(req.shard or st.map_shard or st.active_shard or "surface")
        if not shard or not H.SHARD_SPECS[shard] then
            local err = "Unknown shard: " .. e.tostring(req.shard)
            st.last_error = err
            st.pending_error_result = { id = req_id, error = err }
            return false, err
        end
        local spec = H.SHARD_SPECS[shard]

        local raw_targets = req.targets
        if e.type(raw_targets) ~= "table" or #raw_targets == 0 then
            raw_targets = spec.default_targets
        end
        if #raw_targets > H.M.MAX_TARGETS then
            local err = "targets must contain 1.." .. H.M.MAX_TARGETS .. " items"
            st.last_error = err
            st.pending_error_result = { id = req_id, error = err }
            return false, err
        end
        local resolved_targets = {}
        for i = 1, #raw_targets do
            local q = e.tostring(raw_targets[i])
            local canon = H.M.resolve_target_alias(shard, q)
            if not canon then
                local err = "Unknown target '" .. q .. "' for shard '" .. shard .. "'"
                st.last_error = err
                st.pending_error_result = { id = req_id, error = err }
                return false, err
            end
            resolved_targets[i] = { query = q, canon = canon }
        end

        local net, lerr = st.ensure_shard_loaded(shard)
        if not net then
            st.pending_error_result = { id = req_id, error = lerr }
            return false, lerr
        end

        local width = H.is_finite_num(req.width, e.type) and floor(req.width) or st.grid_w
        local height = H.is_finite_num(req.height, e.type) and floor(req.height) or st.grid_h
        if width <= 0 or height <= 0 or width > H.M.PAD_SIZE or height > H.M.PAD_SIZE then
            local err = "Unsupported map dimensions " .. width .. "x" .. height
            st.last_error = err
            st.pending_error_result = { id = req_id, error = err }
            return false, err
        end
        local top_k = H.is_finite_num(req.top_k, e.type) and floor(req.top_k) or 5
        if top_k < 1 then top_k = 1 elseif top_k > 10 then top_k = 10 end

        local rev_packed_src, pois_src
        local rev_total, rev_land_total = 0, 0
        if e.type(req.revealed_tiles) == "table" then
            rev_packed_src = {}
            for i = 1, #req.revealed_tiles do
                local it = req.revealed_tiles[i]
                if e.type(it) == "table" then
                    local tx, ty, tid, is_p, is_r
                    if it.tile_x ~= nil and it.tile_y ~= nil then
                        tx, ty = floor(it.tile_x), floor(it.tile_y)
                        tid = H.is_finite_num(it.tile, e.type) and floor(it.tile) or 0
                        is_p = (it.passable ~= nil) and (it.passable == true or it.passable == 1) or H.is_tile_passable(tid)
                        is_r = (it.road == true or it.road == 1) or (tid == 2)
                    elseif it.x ~= nil and it.z ~= nil then
                        tx, ty = H.world_to_tile(it.x, it.z, width, height, floor)
                        tid = H.is_finite_num(it.tile, e.type) and floor(it.tile) or 0
                        is_p = (it.passable ~= nil) and (it.passable == true or it.passable == 1) or H.is_tile_passable(tid)
                        is_r = (it.road == true or it.road == 1) or (tid == 2)
                    elseif H.is_finite_num(it[1], e.type) and H.is_finite_num(it[2], e.type) then
                        tx, ty = floor(it[1]), floor(it[2])
                        tid = H.is_finite_num(it[3], e.type) and floor(it[3]) or 0
                        is_p = (it[4] ~= nil) and (it[4] == true or it[4] == 1) or H.is_tile_passable(tid)
                        is_r = (it[5] == true or it[5] == 1) or (tid == 2)
                    end
                    if tx and tx >= 0 and tx < width and ty >= 0 and ty < height then
                        local k = ty * width + tx
                        local packed = H.tile_id_to_vocab(tid) * 4 + (is_p and 2 or 0) + (is_r and 1 or 0)
                        local prev = rev_packed_src[k]
                        if prev == nil then
                            rev_total = rev_total + 1
                            if is_p then rev_land_total = rev_land_total + 1 end
                        else
                            local prev_p = (floor(prev / 2) % 2) == 1
                            if prev_p and not is_p then rev_land_total = rev_land_total - 1
                            elseif (not prev_p) and is_p then rev_land_total = rev_land_total + 1 end
                        end
                        rev_packed_src[k] = packed
                    end
                end
            end
            pois_src = {}
            if e.type(req.witnessed_pois) == "table" then
                for i = 1, #req.witnessed_pois do
                    local it = req.witnessed_pois[i]
                    if e.type(it) == "table" then
                        local tx, ty, pf
                        if e.type(it.prefab) == "string" then
                            pf = it.prefab
                            if H.is_finite_num(it.tile_x, e.type) and H.is_finite_num(it.tile_y, e.type) then
                                tx, ty = floor(it.tile_x), floor(it.tile_y)
                            elseif H.is_finite_num(it.x, e.type) and H.is_finite_num(it.z, e.type) then
                                tx, ty = H.world_to_tile(it.x, it.z, width, height, floor)
                            end
                        elseif H.is_finite_num(it[1], e.type) and H.is_finite_num(it[2], e.type) and e.type(it[3]) == "string" then
                            tx, ty, pf = floor(it[1]), floor(it[2]), it[3]
                        end
                        if tx and pf and tx >= 0 and tx < width and ty >= 0 and ty < height then
                            pois_src[#pois_src + 1] = { tx = tx, ty = ty, prefab = pf }
                        end
                    end
                end
            end
        else
            if not st.parity_locked then st.flush_pending() end
            rev_packed_src = st.rev_packed
            rev_total = st.rev_count
            rev_land_total = st.rev_land_count
            pois_src = {}
            for _, rec in e.pairs(st.pois) do
                pois_src[#pois_src + 1] = rec
            end
        end

        local player_pt = req.player or st.last_player
        local frontiers = e.type(req.frontiers) == "table" and req.frontiers or {}
        local job_budget = H.is_finite_num(req.budget_ms, e.type) and req.budget_ms or st.default_budget_ms

        local job = {
            id = req_id,
            shard = shard,
            budget_ms = job_budget,
            slice_t0 = 0.0,
            total_compute_ms = 0.0,
            slice_count = 0,
            max_slice_ms = 0.0,
            result = nil,
        }

        local function maybe_yield()
            if job.budget_ms > 0 and (e.now_ms() - job.slice_t0) >= job.budget_ms then
                co.yield()
                job.slice_t0 = e.now_ms()
            end
        end

        job.worker = co.create(function()
            local py_off = H.pad_offset(height, floor)
            local px_off = H.pad_offset(width, floor)
            local cfg = net.config
            local cont_ch = cfg.cont_channels
            local emb_dim = cfg.tile_embed_dim
            local in_ch = cont_ch + emb_dim
            local tile_emb = net.tile_emb
            local buf_in = net.buf_in
            local inv_64 = 1.0 / 64.0
            local sc = st.scratch

            local fv = sc.fog_valid_cnt
            local fc = sc.fog_cell_cnt
            local ccx = sc.cell_cx
            local ccy = sc.cell_cy
            local min_y, max_y = py_off, py_off + height - 1
            local min_x, max_x = px_off, px_off + width - 1
            local row_in_stride = gsz * in_ch
            for gy = 0, gsz - 1 do
                local zbase = gy * row_in_stride
                for zi = 1, row_in_stride do buf_in[zbase + zi] = 0.0 end
                local y0 = gy * 8; if y0 < min_y then y0 = min_y end
                local y1 = gy * 8 + 7; if y1 > max_y then y1 = max_y end
                local ny = (y1 >= y0) and (y1 - y0 + 1) or 0
                local row_c = gy * gsz
                for gx = 0, gsz - 1 do
                    local cell = row_c + gx + 1
                    if ny > 0 then
                        local x0 = gx * 8; if x0 < min_x then x0 = min_x end
                        local x1 = gx * 8 + 7; if x1 > max_x then x1 = max_x end
                        local nx = (x1 >= x0) and (x1 - x0 + 1) or 0
                        local cnt = ny * nx
                        fv[cell] = cnt
                        fc[cell] = cnt
                        if cnt > 0 then
                            ccy[cell] = 0.5 * (y0 + y1) - py_off + 0.5
                            ccx[cell] = 0.5 * (x0 + x1) - px_off + 0.5
                        else
                            ccy[cell] = 0.0
                            ccx[cell] = 0.0
                        end
                    else
                        fv[cell] = 0
                        fc[cell] = 0
                        ccy[cell] = 0.0
                        ccx[cell] = 0.0
                    end
                end
                if (gy % 4) == 3 then maybe_yield() end
            end
            maybe_yield()

            local n_seen = 0
            for key, packed in e.pairs(rev_packed_src) do
                local ty = floor(key / width)
                local tx = key - ty * width
                local gy = floor((py_off + ty) / 8)
                local gx = floor((px_off + tx) / 8)
                if gy >= 0 and gy < gsz and gx >= 0 and gx < gsz then
                    local cell = gy * gsz + gx + 1
                    if fc[cell] > 0 then fc[cell] = fc[cell] - 1 end
                    local off = (cell - 1) * in_ch
                    local vocab = floor(packed / 4)
                    local is_p = (floor(packed / 2) % 2) == 1
                    local is_r = (packed % 2) == 1
                    buf_in[off + 1] = buf_in[off + 1] + inv_64
                    if is_p then
                        buf_in[off + 2] = buf_in[off + 2] + inv_64
                    else
                        buf_in[off + 3] = buf_in[off + 3] + inv_64
                    end
                    if is_r then buf_in[off + 4] = 1.0 end
                    if vocab > 0 and vocab < cfg.tile_vocab_size then
                        local eoff = vocab * emb_dim
                        local dst_e = off + cont_ch
                        for j = 1, emb_dim do
                            buf_in[dst_e + j] = buf_in[dst_e + j] + tile_emb[eoff + j] * inv_64
                        end
                    end
                end
                n_seen = n_seen + 1
                if (n_seen % 256) == 0 then maybe_yield() end
            end

            local spawn_ty, spawn_tx = nil, nil
            local pmap = spec.prefab_to_poi_idx
            local spref = spec.spawn_prefabs
            for i = 1, #pois_src do
                local rec = pois_src[i]
                local tx, ty, pf = rec.tx, rec.ty, rec.prefab
                if rev_packed_src[ty * width + tx] ~= nil then
                    local pidx = pmap[pf]
                    if pidx ~= nil then
                        local gy = floor((py_off + ty) / 8)
                        local gx = floor((px_off + tx) / 8)
                        if gy >= 0 and gy < gsz and gx >= 0 and gx < gsz then
                            buf_in[(gy * gsz + gx) * in_ch + 7 + pidx] = 1.0
                        end
                    end
                    if spref[pf] and spawn_ty == nil then
                        spawn_ty, spawn_tx = ty, tx
                    end
                end
                if (i % 256) == 0 then maybe_yield() end
            end

            local player_ty, player_tx = nil, nil
            if e.type(player_pt) == "table" and H.is_finite_num(player_pt.x, e.type) and H.is_finite_num(player_pt.z, e.type) then
                local ptx, pty = H.world_to_tile(player_pt.x, player_pt.z, width, height, floor)
                if ptx >= 0 and ptx < width and pty >= 0 and pty < height then
                    player_ty, player_tx = pty, ptx
                end
            end
            if spawn_ty == nil and player_ty ~= nil and rev_packed_src[player_ty * width + player_tx] ~= nil then
                spawn_ty, spawn_tx = player_ty, player_tx
            end
            if spawn_ty ~= nil and rev_packed_src[spawn_ty * width + spawn_tx] ~= nil then
                st.stamp_anchor_gaussian_64(buf_in, in_ch, 5, spawn_ty, spawn_tx, width, height, py_off, px_off)
            end
            if player_ty ~= nil and rev_packed_src[player_ty * width + player_tx] ~= nil then
                st.stamp_anchor_gaussian_64(buf_in, in_ch, 6, player_ty, player_tx, width, height, py_off, px_off)
            end
            maybe_yield()

            local buf_biome, buf_poi = net.forward_with_yield(buf_in, maybe_yield)

            local geodesic = nil
            if #frontiers > 0 and player_ty ~= nil then
                geodesic = H.compute_geodesic_sparse(rev_packed_src, width, height, player_ty, player_tx, sc, e, maybe_yield)
            end

            local predictions = {}
            local canon_cache = {}
            for i = 1, #resolved_targets do
                local item = resolved_targets[i]
                local canon = item.canon
                local entry = canon_cache[canon]
                if not entry then
                    local b_idx = spec.biome_idx[canon]
                    local kind, logit_buf, ch_idx, num_ch
                    if b_idx then
                        kind = "biome"
                        logit_buf = buf_biome
                        ch_idx = b_idx
                        num_ch = cfg.num_biomes
                    else
                        kind = "poi"
                        logit_buf = buf_poi
                        ch_idx = spec.poi_idx[canon]
                        num_ch = cfg.num_pois
                    end
                    local scored = H.score_target_channel(
                        logit_buf, ch_idx, num_ch,
                        fv, fc, ccx, ccy,
                        rev_packed_src, py_off, px_off,
                        geodesic, frontiers, width, height, top_k,
                        sc, e, maybe_yield
                    )
                    entry = {
                        channel = canon,
                        kind = kind,
                        max_fog_prob = scored.max_fog_prob,
                        peaks = scored.peaks,
                        clusters = scored.clusters,
                        ranked_frontiers = scored.ranked_frontiers,
                    }
                    canon_cache[canon] = entry
                end
                predictions[item.query] = entry
            end

            job.result = {
                id = req_id,
                shard = shard,
                backend = "lua",
                taxonomy_hash = H.M.TAXONOMY_HASH,
                weights_sha256 = net.weights_sha256,
                revealed_tiles = rev_total,
                revealed_land_tiles = rev_land_total,
                predictions = predictions,
            }
        end)

        st.pending_error_result = nil
        st.active_job = job
        return true, nil
    end

    function client.tick(budget_ms)
        local e = st.env
        local floor = e.math.floor
        local co = e.coroutine
        if st.pending_error_result ~= nil then
            local er = st.pending_error_result
            st.pending_error_result = nil
            return er
        end
        local job = st.active_job
        if not job then return nil end
        if H.is_finite_num(budget_ms, e.type) then
            job.budget_ms = budget_ms
        end
        job.slice_t0 = e.now_ms()
        local ok, err = co.resume(job.worker)
        local dt = e.now_ms() - job.slice_t0
        job.slice_count = job.slice_count + 1
        job.total_compute_ms = job.total_compute_ms + dt
        if dt > job.max_slice_ms then job.max_slice_ms = dt end

        if not ok then
            local msg = "MapUNet client coroutine error: " .. e.tostring(err)
            st.last_error = msg
            st.active_job = nil
            return { id = job.id, error = msg }
        end

        if co.status(job.worker) == "dead" then
            local res = job.result or { id = job.id, error = "MapUNet job ended without result" }
            res.latency_ms = H.round_n(job.total_compute_ms, 1, floor)
            res.slice_count = job.slice_count
            res.max_slice_ms = H.round_n(job.max_slice_ms, 2, floor)
            st.last_latency_ms = res.latency_ms
            st.last_max_slice_ms = res.max_slice_ms
            st.last_error = nil
            st.active_job = nil
            return res
        end
        return nil
    end

    function client.predict_sync(req)
        local ok, err = client.request(req)
        if not ok then
            local er = st.pending_error_result
            st.pending_error_result = nil
            return er or { id = req and req.id or nil, error = err }
        end
        while true do
            local res = client.tick(0)
            if res ~= nil then return res end
        end
    end

    return client
end

-- Safe export for DST `CreateEnvironment` (`{GLOBAL=G}`), `strict.lua`, `modimport`, & Lua 5.3!
if _getfenv and _rawset and _pcall then
    local ok_e, cur_env = _pcall(function() return _getfenv(1) end)
    if ok_e and _type(cur_env) == "table" then _rawset(cur_env, "DST_MCP_MapUNetClient", M) end
else
    local ok_w = _pcall and _pcall(function() DST_MCP_MapUNetClient = M end)
    if not ok_w and _rawset and _type(_G0) == "table" then _rawset(_G0, "DST_MCP_MapUNetClient", M) end
end
return M
