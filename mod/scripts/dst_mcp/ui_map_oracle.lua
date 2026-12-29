-- Constant Mind — Pure-Lua Map Oracle Controller & UI (`DST_MCP_UiMapOracle`).
-- Provides:
--   1. Standalone local revealed-tile & POI survey decoupled from any network loop.
--   2. MapScreen camera-heading-aligned pooled heatmap (0 GC allocs/frame),
--      top-K POI cluster pins, ranked frontier chevrons, and docked collapsible
--      shard-aware Biome & POI Picker Drawer (capturing scroll zoom on hover).
--   3. Screen-edge directional compass arrow + on-screen badge with auto-clear on witness.
--   4. Optional corner HUD minimap ("ConstantMindMiniMap", default OFF) obeying
--      all Klei singleton MiniMap safeguards (auto-yield to Minimap HUD & MapScreen).
-- 100% DST Client Mod Sandbox & `strict.lua` safe (all stdlib bound from GLOBAL).

local _RG = rawget
local _G0 = _RG and (_RG(_G, "GLOBAL") or _G) or GLOBAL
local _rawget = _RG or (_G0 and _G0.rawget)
local _rawset = _G0 and _G0.rawset
local _pcall = _G0 and _G0.pcall
local _type = _G0 and _G0.type
local _getfenv = _G0 and _G0.getfenv

local M = {}

local HEAT_POOL_SIZE = 160
local PEAK_POOL_SIZE = 5
local FRONTIER_POOL_SIZE = 3
local DRAWER_PAGE_SIZE = 9

-- Shard-aware player-facing MapUNet v3 catalog (clean lore labels, zero technical jargon).
local CATALOG = {
    surface = {
        default_target = "poi_pigking",
        pois = {
            {channel = "poi_pigking", label = "Pig King", prefabs = {"pigking"}, unique = true, icon = "pigking.png", atlas = "minimap/minimap_data1.xml"},
            {channel = "poi_pighouse", label = "Pig Houses", prefabs = {"pighouse"}, icon = "pighouse.png", atlas = "minimap/minimap_data1.xml"},
            {channel = "poi_gold_rock", label = "Gold Boulders", prefabs = {"rock2"}},
            {channel = "poi_beefalo", label = "Beefalo Herd", prefabs = {"beefalo"}},
            {channel = "poi_livingtree", label = "Living Tree", prefabs = {"livingtree", "livingtree_halloween"}, client_channel = "biome_forest"},
            {channel = "poi_mandrake", label = "Mandrakes", prefabs = {"mandrake_planted"}, client_channel = false},
            {channel = "poi_junkyard", label = "Junkyard", prefabs = {"junk_pile_big"}, unique = true, client_channel = false},
            {channel = "poi_terrarium", label = "Terrarium", prefabs = {"terrariumchest"}, unique = true, client_channel = false},
            {channel = "poi_spiderden", label = "Spider Dens", prefabs = {"spiderden", "spiderden_2", "spiderden_3"}, icon = "spiderden.png", atlas = "minimap/minimap_data2.xml"},
            {channel = "poi_tallbirdnest", label = "Tallbird Nests", prefabs = {"tallbirdnest"}, icon = "tallbirdnest.png", atlas = "minimap/minimap_data2.xml"},
            {channel = "poi_reeds", label = "Swamp Reeds", prefabs = {"reeds"}},
            {channel = "poi_clockworks", label = "Clockworks", prefabs = {"bishop", "knight", "rook", "sculpture_rook", "sculpture_bishop", "sculpture_knight"}},
            {channel = "poi_walrus_camp", label = "Walrus Camp", prefabs = {"walrus_camp"}},
            {channel = "poi_cave_entrance", label = "Cave Sinkhole", prefabs = {"cave_entrance", "cave_entrance_open"}},
            {channel = "poi_wormhole", label = "Wormholes", prefabs = {"wormhole"}, icon = "wormhole.png", atlas = "minimap/minimap_data2.xml"},
            {channel = "poi_moonbase", label = "Moonstone", prefabs = {"moonbase"}, unique = true},
            {channel = "poi_glommer", label = "Glommer Statue", prefabs = {"statueglommer"}, unique = true, icon = "statueglommer.png", atlas = "minimap/minimap_data3.xml"},
            {channel = "poi_dragonfly", label = "Dragonfly Arena", prefabs = {"dragonfly_spawner", "lava_pond"}, unique = true},
            {channel = "poi_oasis", label = "Oasis Lake", prefabs = {"oasislake"}, unique = true, icon = "oasis_cactus.png", atlas = "minimap/minimap_data2.xml"},
            {channel = "poi_beehive", label = "Beehives", prefabs = {"beehive", "wasphive"}, icon = "beequeenhive.png", atlas = "minimap/minimap_data2.xml"},
            {channel = "poi_cactus", label = "Cacti", prefabs = {"cactus", "oasis_cactus"}},
            {channel = "poi_berrybush", label = "Berry Bushes", prefabs = {"berrybush", "berrybush2", "berrybush_juicy"}},
            {channel = "poi_grass", label = "Grass Tufts", prefabs = {"grass"}},
            {channel = "poi_twigs", label = "Saplings", prefabs = {"sapling", "sapling_moon", "twiggytree"}},
            {channel = "poi_resurrectionstone", label = "Touch Stone", prefabs = {"resurrectionstone"}},
            {channel = "poi_crabking", label = "Crab King", prefabs = {"crabking_spawner", "crabking"}, unique = true, client_channel = false},
            {channel = "poi_pearl", label = "Hermit Island", prefabs = {"hermithouse_construction1", "hermithouse_construction2", "hermithouse_construction3", "hermithouse", "hermitcrab"}, unique = true, client_channel = false},
            {channel = "poi_moon_quay", label = "Moon Quay", prefabs = {"monkeyqueen", "monkeyisland_portal"}, unique = true, client_channel = false},
            {channel = "poi_mangroves", label = "Waterlogged Trees", prefabs = {"watertree_pillar"}, client_channel = false},
        },
        biomes = {
            {channel = "biome_pig_king", label = "Pig King Forest", prefabs = {"pigking", "statueglommer"}},
            {channel = "biome_pig_village", label = "Pig Village", prefabs = {"pighouse"}},
            {channel = "biome_forest_all", label = "Evergreen Forest", terrains = {"FOREST"}, client_channel = "biome_forest"},
            {channel = "biome_moonstone_forest", label = "Moonstone Forest", prefabs = {"moonbase"}, client_channel = "biome_forest"},
            {channel = "biome_mandrake_forest", label = "Mandrake Forest", prefabs = {"mandrake_planted"}, client_channel = "biome_deciduous_other"},
            {channel = "biome_deep_forest", label = "Deep Forest", terrains = {"FOREST"}, client_channel = "biome_forest"},
            {channel = "biome_triple_mactusk", label = "Triple MacTusk", prefabs = {"walrus_camp"}, client_channel = "biome_forest"},
            {channel = "biome_swamp", label = "Swamp / Marsh", terrains = {"MARSH"}},
            {channel = "biome_savanna", label = "Savanna", terrains = {"SAVANNA"}},
            {channel = "biome_rocky_gold", label = "Rocky Goldlands", terrains = {"ROCKY"}},
            {channel = "biome_dragonfly_desert", label = "Badlands Desert", prefabs = {"dragonfly_spawner", "lava_pond"}},
            {channel = "biome_oasis_desert", label = "Oasis Desert", prefabs = {"oasislake"}},
            {channel = "biome_mosaic_meadow", label = "Mosaic Biome"},
            {channel = "biome_spider_quarry", label = "Spider Quarry"},
            {channel = "biome_lunar_island", label = "Lunar Island", terrains = {"PEBBLEBEACH", "METEOR"}},
            {channel = "biome_ocean_waterlogged", label = "Waterlogged Ocean", prefabs = {"watertree_pillar"}, client_channel = false},
        },
    },
    caves = {
        default_target = "biome_ruins_all",
        pois = {
            {channel = "poi_ancient_altar", label = "Ancient Altar", prefabs = {"ancient_altar", "ancient_altar_broken"}},
            {channel = "poi_ancient_guardian", label = "Miniboss Arena", prefabs = {"minotaur", "minotaurchest"}, unique = true},
            {channel = "poi_labyrinth_gateway", label = "Labyrinth Gateway", prefabs = {"minotaur", "minotaurchest"}, confirmed_labyrinth = true, client_channel = "biome_labyrinth"},
            {channel = "poi_lightbulb", label = "Light Bulbs", prefabs = {"flower_cave", "flower_cave_double", "flower_cave_triple", "flower_cave_withered", "flower_cave_double_withered", "flower_cave_triple_withered"}},
            {channel = "poi_glowberry", label = "Glow Berries", prefabs = {"wormlight_plant"}},
            {channel = "poi_lichen", label = "Cave Lichen", prefabs = {"lichen"}},
            {channel = "poi_cave_banana", label = "Cave Bananas", prefabs = {"cave_banana_tree"}},
            {channel = "poi_ruins_clockworks", label = "Ruins Clockworks", prefabs = {"bishop_nightmare", "knight_nightmare", "rook_nightmare", "ruins_statue_head", "ruins_statue_mage"}, icon = "statue_ruins.png", atlas = "minimap/minimap_data3.xml"},
            {channel = "poi_monkeybarrel", label = "Splumonkey Pods", prefabs = {"monkeybarrel"}},
            {channel = "poi_rabbithouse", label = "Bunnyman Village", prefabs = {"rabbithouse"}},
            {channel = "poi_tentacle_pillar", label = "Tentacle Pillars", prefabs = {"tentacle_pillar", "tentacle_pillar_atrium"}},
            {channel = "poi_cave_exit", label = "Cave Stairs", prefabs = {"cave_exit"}},
            {channel = "poi_stalagmite", label = "Stalagmites", prefabs = {"stalagmite", "stalagmite_tall", "stalagmite_med", "stalagmite_low", "stalagmite_tall_med", "stalagmite_tall_low"}},
            {channel = "poi_mushtree", label = "Mushtrees", prefabs = {"mushtree_tall", "mushtree_medium", "mushtree_small", "mushtree_moon"}},
            {channel = "poi_archive_poi", label = "Ancient Archive", prefabs = {"archive_orchestrina_main", "archive_moon_statue", "archive_switch"}, icon = "archive_orchestrina_main.png", atlas = "minimap/minimap_data3.xml"},
            {channel = "poi_toadstool", label = "Toadstool Cap", prefabs = {"toadstool_cap"}},
        },
        biomes = {
            {channel = "biome_ruins_all", label = "The Ruins", terrains = {"TILES", "TILES_GLOW", "TRIM", "TRIM_GLOW", "BRICK", "BRICK_GLOW"}},
            {channel = "biome_labyrinth", label = "Labyrinth", prefabs = {"minotaur", "minotaurchest"}, confirmed_labyrinth = true},
            {channel = "biome_labyrinth_approach", label = "Labyrinth Approach", prefabs = {"minotaur", "minotaurchest"}, confirmed_labyrinth = true, client_channel = "biome_labyrinth"},
            {channel = "biome_mud", label = "Mud / Light Bulbs", terrains = {"MUD"}},
            {channel = "biome_ruins_sacred", label = "Ruins Sacred", prefabs = {"ancient_altar", "ancient_altar_broken"}},
            {channel = "biome_ruins_military", label = "Ruins Military", prefabs = {"rook_nightmare", "bishop_nightmare", "knight_nightmare"}},
            {channel = "biome_ruins_village", label = "Ruins Village", prefabs = {"monkeybarrel"}},
            {channel = "biome_ruins_wilds", label = "Ruins Wilds", prefabs = {"lichen", "cave_banana_tree"}},
            {channel = "biome_toadstool_mud", label = "Toadstool Mud", prefabs = {"toadstool_cap"}, client_channel = "poi_toadstool"},
            {channel = "biome_toadstool_cave", label = "Toadstool Cave", prefabs = {"toadstool_cap"}, client_channel = "poi_toadstool"},
            {channel = "biome_atrium", label = "Atrium", icon = "atrium_gate_active.png", atlas = "minimap/minimap_data3.xml"},
            {channel = "biome_lunar_grotto", label = "Lunar Grotto"},
            {channel = "biome_archive", label = "Archive Biome", prefabs = {"archive_orchestrina_main"}},
            {channel = "biome_blue_mushtree", label = "Blue Mushtree", prefabs = {"mushtree_tall"}},
            {channel = "biome_green_mushtree", label = "Green Mushtree"},
            {channel = "biome_red_mushtree", label = "Red Mushtree"},
        },
    },
}

M.CATALOG = CATALOG

local function resolve_env(G)
    if G == nil then G = _G0 end
    local rg = (G and G.rawget) or _rawget
    local function getg(k)
        if rg and G then return rg(G, k) end
        return G and G[k] or nil
    end
    return {
        G = G,
        pairs = getg("pairs"),
        ipairs = getg("ipairs"),
        type = getg("type"),
        tostring = getg("tostring"),
        tonumber = getg("tonumber"),
        pcall = getg("pcall"),
        math = getg("math"),
        table = getg("table"),
        string = getg("string"),
        require = getg("require"),
    }
end

local function find_entry(shard, channel, ipairs_fn)
    local sc = CATALOG[shard]
    if not sc then return nil end
    for _, list in ipairs_fn({sc.pois, sc.biomes}) do
        for _, it in ipairs_fn(list) do
            if it.channel == channel then return it end
        end
    end
    return nil
end

local function client_channel_for(shard, channel, ipairs_fn)
    local entry = find_entry(shard, channel, ipairs_fn)
    if not entry then return nil end
    if entry.client_channel == false then return nil end
    if entry.client_channel ~= nil then return entry.client_channel end
    return channel
end

local function clamp(v, lo, hi)
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- Warm amber -> gold -> vermilion ramp (solid colors, no flashing).
local function heat_color(norm_p, max_alpha)
    local t = clamp(norm_p, 0, 1)
    local r = 0.92 + 0.08 * t
    local g = 0.72 - 0.34 * t
    local b = 0.16 - 0.08 * t
    local a = clamp(max_alpha * (0.28 + 0.72 * t), 0.06, 0.45)
    return r, g, b, a
end

-- Extract top fog heatmap cells directly from active MobileUNet-64 buffers (0 GC allocs!).
local function extract_heatmap(net, channel, grid_w, grid_h, out_x, out_z, out_p, env)
    if not net or not net.config or not net.buf_in then return 0, 0.0 end
    local cfg = net.config
    local gsz = cfg.grid_size or 64
    local in_ch = (cfg.cont_channels or 32) + (cfg.tile_embed_dim or 8)
    local ch_idx, logit_buf, num_ch = nil, nil, nil
    if net.biomes and net.buf_biome then
        for i = 1, #net.biomes do
            if net.biomes[i] == channel then
                ch_idx, logit_buf, num_ch = i, net.buf_biome, cfg.num_biomes or #net.biomes
                break
            end
        end
    end
    if not ch_idx and net.pois and net.buf_poi then
        for i = 1, #net.pois do
            if net.pois[i] == channel then
                ch_idx, logit_buf, num_ch = i, net.buf_poi, cfg.num_pois or #net.pois
                break
            end
        end
    end
    if not ch_idx or not logit_buf then return 0, 0.0 end

    local floor = env.math.floor
    local exp = env.math.exp
    local pad_size = 512
    local w = grid_w or 511
    local h = grid_h or 511
    local px_off = floor((pad_size - w) / 2)
    local py_off = floor((pad_size - h) / 2)
    local min_gx = floor(px_off / 8)
    local max_gx = floor((px_off + w - 1) / 8)
    local min_gy = floor(py_off / 8)
    local max_gy = floor((py_off + h - 1) / 8)
    local buf_in = net.buf_in

    -- Pass 1: find max fog probability across valid unrevealed in-bounds cells (< 25% revealed).
    local max_p = 0.0
    for gy = min_gy, max_gy do
        local row_c = gy * gsz
        for gx = min_gx, max_gx do
            local cell0 = row_c + gx
            if (buf_in[cell0 * in_ch + 1] or 0.0) < 0.25 then
                local lg = logit_buf[cell0 * num_ch + ch_idx] or -20.0
                if lg > 20.0 then lg = 20.0 elseif lg < -20.0 then lg = -20.0 end
                local p = 1.0 / (1.0 + exp(-lg))
                if p > max_p then max_p = p end
            end
        end
    end
    if max_p < 0.04 then return 0, max_p end

    -- Pass 2: collect up to HEAT_POOL_SIZE highest-probability cells above dynamic threshold.
    local thresh = max_p * 0.38
    if thresh < 0.04 then thresh = 0.04 end
    local count = 0
    local min_kept_p = 1.0
    local min_kept_i = 1
    for gy = min_gy, max_gy do
        local row_c = gy * gsz
        local ty_center = gy * 8 + 4.0 - py_off
        local wz = (ty_center - h * 0.5) * 4.0
        for gx = min_gx, max_gx do
            local cell0 = row_c + gx
            if (buf_in[cell0 * in_ch + 1] or 0.0) < 0.25 then
                local lg = logit_buf[cell0 * num_ch + ch_idx] or -20.0
                if lg > 20.0 then lg = 20.0 elseif lg < -20.0 then lg = -20.0 end
                local p = 1.0 / (1.0 + exp(-lg))
                if p >= thresh then
                    local tx_center = gx * 8 + 4.0 - px_off
                    local wx = (tx_center - w * 0.5) * 4.0
                    if count < HEAT_POOL_SIZE then
                        count = count + 1
                        out_x[count] = wx
                        out_z[count] = wz
                        out_p[count] = p
                        if p < min_kept_p then
                            min_kept_p = p
                            min_kept_i = count
                        end
                    elseif p > min_kept_p then
                        out_x[min_kept_i] = wx
                        out_z[min_kept_i] = wz
                        out_p[min_kept_i] = p
                        min_kept_p = out_p[1]
                        min_kept_i = 1
                        for k = 2, count do
                            if out_p[k] < min_kept_p then
                                min_kept_p = out_p[k]
                                min_kept_i = k
                            end
                        end
                    end
                end
            end
        end
    end
    return count, max_p
end

local H = {
    CATALOG = CATALOG,
    HEAT_POOL_SIZE = HEAT_POOL_SIZE,
    PEAK_POOL_SIZE = PEAK_POOL_SIZE,
    FRONTIER_POOL_SIZE = FRONTIER_POOL_SIZE,
    DRAWER_PAGE_SIZE = DRAWER_PAGE_SIZE,
    resolve_env = resolve_env,
    find_entry = find_entry,
    client_channel_for = client_channel_for,
    clamp = clamp,
    heat_color = heat_color,
    extract_heatmap = extract_heatmap,
}

function M.new(G, hooks)
    local env = H.resolve_env(G)
    hooks = hooks or {}

    -- Preallocated heatmap buffers (zero GC allocations during MapScreen refresh!)
    local hx, hz, hp = {}, {}, {}
    for i = 1, H.HEAT_POOL_SIZE do
        hx[i], hz[i], hp[i] = 0.0, 0.0, 0.0
    end

    local st = {
        env = env,
        hooks = hooks,
        shard = nil,
        world_id = nil,
        selected_target = nil,
        overlay_visible = true,
        drawer_collapsed = false,
        drawer_tab = "pois",
        drawer_page = 1,

        latest_result = nil,
        latest_result_seq = 0,
        last_survey_at = -100,
        last_infer_at = -100,
        last_infer_tiles = 0,
        pending_infer = false,
        query_seq = 0,
        witnessed = {},        -- [channel] = {x, z, at}
        last_frontiers = {},
        last_player = nil,
        grid_w = 511,
        grid_h = 511,

        -- Cached heatmap extraction for active target
        heat_x = hx,
        heat_z = hz,
        heat_p = hp,
        heat_count = 0,
        heat_max_p = 0.0,
        heat_channel = nil,
        heat_result_seq = -1,

        -- Live UI widget handles
        mapscreen_state = nil,
        compass_widget = nil,
        corner_minimap = nil,
        corner_minimap_yielded = false,
        corner_minimap_was_open = false,
        corner_zoom = 4.0,
    }

    local function pref_get(k, fallback)
        if hooks.pref_get then
            local v = hooks.pref_get(k)
            if v ~= nil then return v end
        end
        return fallback
    end

    local function pref_set(k, v)
        if hooks.pref_set then hooks.pref_set(k, v) end
    end

    local function now_time()
        return hooks.now and hooks.now() or 0
    end

    local function register_ui_root(widget)
        if hooks.register_ui_root and widget then hooks.register_ui_root(widget) end
    end

    local function unregister_ui_root(widget)
        if hooks.unregister_ui_root and widget then hooks.unregister_ui_root(widget) end
    end

    local function current_shard()
        if hooks.get_shard then return hooks.get_shard() end
        local w = env.G and env.G.TheWorld
        if not w then return nil end
        return (w.HasTag and w:HasTag("cave")) and "caves" or "surface"
    end

    local function ensure_selected_target(shard)
        if not shard or not H.CATALOG[shard] then return nil end
        if st.shard ~= shard then
            st.shard = shard
            local pref_key = "selected_target_" .. shard
            local saved = pref_get(pref_key, nil)
            if saved and H.find_entry(shard, saved, env.ipairs) then
                st.selected_target = saved
            else
                st.selected_target = H.CATALOG[shard].default_target
            end
            st.drawer_page = 1
            st.latest_result = nil
            st.latest_result_seq = st.latest_result_seq + 1
            st.witnessed = {}
            st.last_infer_tiles = 0
            st.heat_count = 0
            st.heat_channel = nil
            st.heat_result_seq = -1
        end
        if not st.selected_target or not H.find_entry(shard, st.selected_target, env.ipairs) then
            st.selected_target = H.CATALOG[shard].default_target
        end
        return st.selected_target
    end

    local function confirmed_labyrinth_survey(terrain, map_samples, dropperweb)
        -- Raw BRICK/BRICK_GLOW occurs outside the Labyrinth on 100% of worlds (Sacred/Military/Atrium).
        -- Require a witnessed dropperweb beside void-bounded brick samples to confirm Labyrinth contact.
        if not dropperweb then return nil end
        local dx0, dz0 = dropperweb.x or 0, dropperweb.z or 0
        local saw_brick, saw_void = false, false
        local bx, bz = dx0, dz0
        local function inspect_sample(s)
            if not s or not s.terrain_type then return end
            local sx, sz = s.x or 0, s.z or 0
            local d2 = (sx - dx0) * (sx - dx0) + (sz - dz0) * (sz - dz0)
            if d2 > 576.0 then return end -- within 24u of dropperweb
            local tt = s.terrain_type
            if (tt == "BRICK" or tt == "BRICK_GLOW") and s.passable ~= false then
                saw_brick = true
                bx, bz = sx, sz
            elseif tt == "IMPASSABLE" and s.passable == false then
                saw_void = true
            end
        end
        inspect_sample(terrain)
        if map_samples then
            for _, s in env.ipairs(map_samples) do inspect_sample(s) end
        end
        if saw_brick and saw_void then
            return {x = bx, z = bz}
        end
        return nil
    end

    local function record_witnessed_from_survey(shard, terrain, map_samples, structures, targets, watched_pois, mobs, threats)
        local sc = H.CATALOG[shard]
        if not sc then return end
        local t = now_time()
        local seen_prefab = {}
        for _, list in env.ipairs({structures or {}, targets or {}, watched_pois or {}, mobs or {}, threats or {}}) do
            for _, item in env.ipairs(list) do
                if item and item.prefab and item.dead ~= true and not seen_prefab[item.prefab] then
                    seen_prefab[item.prefab] = item
                end
            end
        end
        local cur_terrain = terrain and terrain.terrain_type or nil
        local newly_seen = false
        for _, group in env.ipairs({sc.pois, sc.biomes}) do
            for _, entry in env.ipairs(group) do
                if not st.witnessed[entry.channel] then
                    if entry.prefabs then
                        for _, pf in env.ipairs(entry.prefabs) do
                            local hit = seen_prefab[pf]
                            if hit then
                                st.witnessed[entry.channel] = {x = hit.x or 0, z = hit.z or 0, at = t}
                                newly_seen = true
                                break
                            end
                        end
                    end
                    if not st.witnessed[entry.channel] and entry.confirmed_labyrinth == true then
                        local lab_hit = confirmed_labyrinth_survey(terrain, map_samples, seen_prefab["dropperweb"])
                        if lab_hit then
                            st.witnessed[entry.channel] = {x = lab_hit.x, z = lab_hit.z, at = t}
                            newly_seen = true
                        end
                    end
                    if not st.witnessed[entry.channel] and cur_terrain and entry.terrains then
                        for _, tt in env.ipairs(entry.terrains) do
                            if tt == cur_terrain then
                                st.witnessed[entry.channel] = {x = terrain.x or 0, z = terrain.z or 0, at = t}
                                newly_seen = true
                                break
                            end
                        end
                    end
                end
            end
        end
        if newly_seen and st.mapscreen_state then
            st.mapscreen_state.dirty = true
        end
    end

    local function build_request_targets(shard, primary)
        local targets = {}
        local seen = {}
        local function add(ch)
            local cc = ch and H.client_channel_for(shard, ch, env.ipairs) or nil
            if cc and not seen[cc] then
                seen[cc] = true
                targets[#targets + 1] = cc
            end
        end
        add(primary)
        local sc = H.CATALOG[shard]
        if sc then
            for i = 1, 4 do
                if sc.pois[i] then add(sc.pois[i].channel) end
            end
            for i = 1, 2 do
                if sc.biomes[i] then add(sc.biomes[i].channel) end
            end
        end
        return targets
    end

    local function maybe_start_inference(force)
        local shard = current_shard()
        if not shard or not hooks.map_unet_accept or not hooks.map_unet_status then return false end
        local status = hooks.map_unet_status()
        if not status or status.error then return false end
        if status.running then
            if force then st.pending_infer = true end
            return false
        end
        local rev = status.revealed_tiles or 0
        if rev < 8 then return false end
        local t = now_time()
        local sel = ensure_selected_target(shard)
        if st.latest_result and st.latest_result.full_id and st.latest_result.predictions[sel]
            and t - st.full_at < 16 then return false end
        local has_sel = st.latest_result and st.latest_result.shard == shard
            and st.latest_result.predictions and st.latest_result.predictions[sel] ~= nil
        if not force then
            if has_sel and (rev - st.last_infer_tiles) < 8 then return false end
            if (t - st.last_infer_at) < 4.0 then return false end
        else
            if has_sel and (rev - st.last_infer_tiles) < 4 and (t - st.last_infer_at) < 2.0 then
                return false
            end
        end
        local req_targets = build_request_targets(shard, sel)
        if #req_targets == 0 then return false end
        st.query_seq = st.query_seq + 1
        local req = {
            id = "cm-map-" .. env.tostring(st.query_seq),
            shard = shard,
            player = st.last_player,
            frontiers = st.last_frontiers or {},
            targets = req_targets,
            top_k = H.PEAK_POOL_SIZE,
        }
        st.last_infer_at = t
        st.last_infer_tiles = rev
        hooks.map_unet_accept(req)
        return true
    end

    local function ensure_heatmap_fresh(shard, target)
        if not target then
            st.heat_count = 0
            return
        end
        if st.heat_channel == target and st.heat_result_seq == st.latest_result_seq then
            return
        end
        local pred = st.latest_result and st.latest_result.predictions and st.latest_result.predictions[target]
        if pred and pred.heat then
            st.heat_count = env.math.min(#pred.heat, H.HEAT_POOL_SIZE)
            st.heat_max_p = pred.max_fog_prob or 0
            for i = 1, st.heat_count do
                local cell = pred.heat[i]
                st.heat_x[i], st.heat_z[i], st.heat_p[i] = cell[1], cell[2], cell[3]
            end
            st.heat_channel, st.heat_result_seq = target, st.latest_result_seq
            return
        end
        local net_target = H.client_channel_for(shard, target, env.ipairs)
        local net = hooks.get_active_net and hooks.get_active_net() or nil
        if not net_target or not net or net.shard ~= shard or not st.latest_result or st.latest_result.shard ~= shard then
            st.heat_count = 0
            st.heat_max_p = 0.0
            st.heat_channel = target
            st.heat_result_seq = st.latest_result_seq
            return
        end
        st.heat_count, st.heat_max_p = H.extract_heatmap(
            net, net_target, st.grid_w, st.grid_h, st.heat_x, st.heat_z, st.heat_p, env
        )
        st.heat_channel = target
        st.heat_result_seq = st.latest_result_seq
    end

    local function is_completed_unique(shard, channel)
        if not channel or not st.witnessed[channel] then return false end
        local entry = H.find_entry(shard, channel, env.ipairs)
        return entry ~= nil and entry.unique == true
    end

    local function best_guidance_point(shard, target, px, pz, player)
        if not target or is_completed_unique(shard, target) then return nil end
        local res = st.latest_result
        if not res or res.shard ~= shard or not res.predictions then return nil end
        local pred = res.predictions[target]
        if not pred then return nil end

        local fr = pred.ranked_frontiers and pred.ranked_frontiers[1] or nil
        if fr and not (fr.x and fr.z) then fr = nil end

        local can_see_mm = player and player.CanSeePointOnMiniMap or nil
        local function is_revealed_near(pt)
            if not (px and pz and pt and pt.x and pt.z) then return false end
            local dx, dz = pt.x - px, pt.z - pz
            if (dx * dx + dz * dz) > 324.0 then return false end -- 18u radius
            return can_see_mm ~= nil and player:CanSeePointOnMiniMap(pt.x, 0, pt.z) == true
        end

        -- Select best still-unrevealed target peak (prefer fr.target_peak_world, else scan pred.peaks).
        local pk_x, pk_z, pk_prob = nil, nil, nil
        local fr_pk = fr and fr.target_peak_world or nil
        if fr_pk and fr_pk.x and fr_pk.z and not is_revealed_near(fr_pk) then
            pk_x, pk_z = fr_pk.x, fr_pk.z
            pk_prob = fr.target_peak_prob or pred.max_fog_prob or 0
        end
        if not pk_x and pred.peaks then
            for i = 1, #pred.peaks do
                local p = pred.peaks[i]
                if p and p.x and p.z and not is_revealed_near(p) then
                    pk_x, pk_z = p.x, p.z
                    pk_prob = p.probability or pred.max_fog_prob or 0
                    break
                end
            end
        end

        if pk_x and pk_z then
            -- Route via intermediate frontier ONLY when far (> 28u) AND bearing diverges > 35 deg (ocean/chasm detour).
            if fr and px and pz then
                local fvx, fvz = fr.x - px, fr.z - pz
                local d_fr_sq = fvx * fvx + fvz * fvz
                if d_fr_sq > 784.0 then -- > 28u
                    local pvx, pvz = pk_x - px, pk_z - pz
                    local d_pk_sq = pvx * pvx + pvz * pvz
                    if d_pk_sq > 1e-6 then
                        local cos_ang = (fvx * pvx + fvz * pvz) / env.math.sqrt(d_fr_sq * d_pk_sq)
                        if cos_ang < 0.819152 then -- cos(35 deg)
                            return fr.x, fr.z, fr.target_peak_prob or pred.max_fog_prob or 0, "frontier"
                        end
                    end
                end
            end
            return pk_x, pk_z, pk_prob, "peak"
        end

        if fr and not is_revealed_near(fr) then
            return fr.x, fr.z, fr.target_peak_prob or pred.max_fog_prob or 0, "frontier"
        end
        return nil
    end

    local oracle = {}
    oracle.best_guidance_point = best_guidance_point

    function oracle.sync_prefs()
        st.overlay_visible = pref_get("map_overlay_default", true) ~= false
    end

    function oracle.on_disconnect()
        if st.corner_minimap and st.corner_minimap.root then
            unregister_ui_root(st.corner_minimap.root)
        end
        if st.mapscreen_state and st.mapscreen_state.drawer then
            unregister_ui_root(st.mapscreen_state.drawer)
        end
        st.corner_minimap = nil
        st.compass_widget = nil
        st.mapscreen_state = nil
        st.corner_minimap_yielded = false
        st.corner_minimap_was_open = false
        st.shard = nil
        st.world_id = nil
        st.latest_result = nil
        st.latest_result_seq = st.latest_result_seq + 1
        st.witnessed = {}
        st.last_frontiers = {}
        st.last_player = nil
        st.last_infer_tiles = 0
        st.pending_infer = false
        st.heat_count = 0
        st.heat_channel = nil
        st.heat_result_seq = -1
    end

    function oracle.on_prediction_result(res)
        if env.type(res) ~= "table" or res.error then return end
        if res.full_id then
            if res.shard ~= current_shard() or not res.predictions[st.selected_target] then return end
            st.full_at = now_time()
        elseif st.latest_result and st.latest_result.full_id and st.latest_result.predictions[st.selected_target]
            and now_time() - st.full_at < 16 then return end
        if not res.full_id and res.predictions and st.selected_target and res.predictions[st.selected_target] == nil then
            local cc = H.client_channel_for(res.shard or current_shard(), st.selected_target, env.ipairs)
            if cc and res.predictions[cc] then
                res.predictions[st.selected_target] = res.predictions[cc]
            end
        end
        st.latest_result = res
        st.latest_result_seq = st.latest_result_seq + 1
        st.heat_result_seq = -1
        if st.mapscreen_state then
            st.mapscreen_state.dirty = true
        end
        if st.pending_infer then
            st.pending_infer = false
            maybe_start_inference(true)
        end
    end

    function oracle.ingest_local_survey(world_id, shard, terrain, map_samples, frontiers, structures, targets, watched_pois, player, mobs, threats)
        if not shard or not H.CATALOG[shard] then return end
        st.last_survey_at = now_time()
        if st.world_id ~= world_id then
            local had_world = (st.world_id ~= nil)
            st.world_id = world_id
            if had_world then
                st.witnessed = {}
                st.last_infer_tiles = 0
                st.latest_result = nil
                st.latest_result_seq = st.latest_result_seq + 1
            end
        end
        local sel = ensure_selected_target(shard)
        if terrain and terrain.tile_center and env.type(terrain.tile_center.x) == "number" then
            local rx = terrain.tile_center.x >= 0
                and env.math.floor(terrain.tile_center.x + 0.5)
                or -env.math.floor(-terrain.tile_center.x + 0.5)
            local dim = (env.math.abs(rx) % 4 == 2) and 511 or 512
            st.grid_w, st.grid_h = dim, dim
        end
        if player and player.Transform then
            local px, _, pz = player.Transform:GetWorldPosition()
            st.last_player = {x = px, z = pz}
        end
        st.last_frontiers = frontiers or {}
        record_witnessed_from_survey(shard, terrain, map_samples, structures, targets, watched_pois, mobs, threats)
        if not hooks.is_combat_active or not hooks.is_combat_active() then
            local near_fr = false
            local res = st.latest_result
            if st.last_player and sel and res and res.shard == shard and res.predictions then
                local pred = res.predictions[sel]
                local fr = pred and pred.ranked_frontiers and pred.ranked_frontiers[1] or nil
                if fr and fr.x and fr.z then
                    local dx = fr.x - st.last_player.x
                    local dz = fr.z - st.last_player.z
                    if (dx * dx + dz * dz) <= 400.0 then -- within 20u of old frontier edge
                        near_fr = true
                    end
                end
            end
            maybe_start_inference(near_fr)
        end
    end

    -- Called periodically from frame_tick/watchdog (throttled to 1.0s) in standalone mode.
    function oracle.tick_standalone_survey()
        local t = now_time()
        if (t - st.last_survey_at) < 1.0 then return false end
        if hooks.lifecycle and hooks.lifecycle() ~= "in_game" then return false end
        if hooks.is_combat_active and hooks.is_combat_active() then return false end
        st.last_survey_at = t
        if not hooks.run_local_survey then return false end
        local ok, info = env.pcall(hooks.run_local_survey)
        if ok and env.type(info) == "table" then
            oracle.ingest_local_survey(
                info.world_id, info.shard, info.terrain, info.map_samples,
                info.frontiers, info.structures, info.targets, info.watched_pois, info.player
            )
            return true
        end
        return false
    end

    function oracle.set_selected_target(channel)
        local shard = current_shard()
        if not shard or not H.find_entry(shard, channel, env.ipairs) then return false end
        st.selected_target = channel
        pref_set("selected_target_" .. shard, channel)
        st.heat_channel = nil
        if st.mapscreen_state then st.mapscreen_state.dirty = true end
        maybe_start_inference(true)
        return true
    end

    function oracle.get_selected_target()
        local shard = current_shard()
        return ensure_selected_target(shard)
    end

    function oracle.toggle_overlay()
        st.overlay_visible = not st.overlay_visible
        pref_set("map_overlay_default", st.overlay_visible)
        if st.mapscreen_state then
            st.mapscreen_state.dirty = true
            if st.mapscreen_state.apply_visibility then
                env.pcall(st.mapscreen_state.apply_visibility)
            end
        end
        return st.overlay_visible
    end

    function oracle.set_overlay_visible(v)
        st.overlay_visible = v == true
        if st.mapscreen_state then
            st.mapscreen_state.dirty = true
            if st.mapscreen_state.apply_visibility then
                env.pcall(st.mapscreen_state.apply_visibility)
            end
        end
    end

    function oracle.get_state()
        local shard = current_shard()
        local sel = ensure_selected_target(shard)
        local entry = shard and sel and H.find_entry(shard, sel, env.ipairs) or nil
        local status = hooks.map_unet_status and hooks.map_unet_status() or {}
        return {
            shard = shard,
            selected_target = sel,
            full_id = st.latest_result and st.latest_result.full_id or nil,
            backend = st.latest_result and st.latest_result.full_id and "full" or "client",
            map_open = st.mapscreen_state ~= nil,
            peaks = st.latest_result and st.latest_result.predictions and st.latest_result.predictions[sel]
                and st.latest_result.predictions[sel].peaks or nil,
            selected_label = entry and entry.label or sel or "",
            overlay_visible = st.overlay_visible,
            witnessed = sel and st.witnessed[sel] or nil,
            selected_unique = entry ~= nil and entry.unique == true,
            completed = is_completed_unique(shard, sel),
            revealed_tiles = status.revealed_tiles or 0,
            running = status.running == true,
            heat_count = st.heat_count,
            has_result = st.latest_result ~= nil and st.latest_result.shard == shard,
        }
    end

    -- -----------------------------------------------------------------------
    -- MapScreen Overlay: Pooled Heatmap + Top-K POI Pins + Frontier Chevrons
    -- + Docked Collapsible Biome & POI Picker Drawer
    -- -----------------------------------------------------------------------
    function oracle.attach_mapscreen(scr)
        if not scr or not scr.minimap or not env.require then return end
        local ok_w, Widget = env.pcall(env.require, "widgets/widget")
        local ok_i, Image = env.pcall(env.require, "widgets/image")
        local ok_t, Text = env.pcall(env.require, "widgets/text")
        local ok_b, ImageButton = env.pcall(env.require, "widgets/imagebutton")
        if not (ok_w and ok_i and ok_t) then return end

        local mstate = {
            scr = scr,
            dirty = true,
            last_zoom = -1,
            last_mx = -999,
            last_my = -999,
            last_seq = -1,
            last_sel = nil,
            heat_pool = {},
            peak_pool = {},
            frontier_pool = {},
            drawer = nil,
            rows = {},
        }
        st.mapscreen_state = mstate

        -- Raw-pixel root parented on `self.minimap` (matches Klei's decorationrootstatic).
        -- Order inside MapWidget MUST stay [bg, img, overlay, decorationroot] so map.tex never covers img/overlay!
        local overlay = scr.minimap:AddChild(Widget("ConstantMindMapOverlay"))
        overlay:SetHAnchor(env.G.ANCHOR_MIDDLE or 0)
        overlay:SetVAnchor(env.G.ANCHOR_MIDDLE or 0)
        overlay:SetClickable(false)
        if scr.decorationrootstatic and overlay.MoveToBack then
            overlay:MoveToBack()
            if scr.minimap.img and scr.minimap.img.MoveToBack then
                scr.minimap.img:MoveToBack()
            end
            if scr.minimap.bg and scr.minimap.bg.MoveToBack then
                scr.minimap.bg:MoveToBack()
            end
        end
        mstate.overlay = overlay

        -- Pre-allocate pooled heatmap tiles (0 GC allocs/frame).
        local heat_root = overlay:AddChild(Widget("ConstantMindHeatPool"))
        heat_root:SetClickable(false)
        for i = 1, H.HEAT_POOL_SIZE do
            local cell = heat_root:AddChild(Image("images/global.xml", "square.tex"))
            cell:SetClickable(false)
            cell:Hide()
            mstate.heat_pool[i] = cell
        end

        -- Pre-allocate pooled top-K POI cluster pins.
        local pin_root = overlay:AddChild(Widget("ConstantMindPinPool"))
        pin_root:SetClickable(false)
        local font = env.G.UIFONT or env.G.BODYTEXTFONT or "talkingfont"
        for i = 1, H.PEAK_POOL_SIZE do
            local holder = pin_root:AddChild(Widget("ConstantMindPin_" .. i))
            holder:SetClickable(false)
            local bg = holder:AddChild(Image("images/global.xml", "square.tex"))
            bg:SetSize(52, 26)
            bg:SetTint(0.11, 0.09, 0.07, 0.90)
            bg:SetClickable(false)
            local border = holder:AddChild(Image("images/global.xml", "square.tex"))
            border:SetSize(56, 30)
            border:SetTint(0.92, 0.72, 0.22, 0.94)
            border:SetClickable(false)
            border:MoveToBack()
            local lbl = holder:AddChild(Text(font, 20, ""))
            lbl:SetColour(0.98, 0.93, 0.78, 1)
            holder:Hide()
            mstate.peak_pool[i] = {root = holder, bg = bg, border = border, lbl = lbl}
        end

        -- Pre-allocate pooled ranked frontier chevrons.
        local fr_root = overlay:AddChild(Widget("ConstantMindFrontierPool"))
        fr_root:SetClickable(false)
        for i = 1, H.FRONTIER_POOL_SIZE do
            local holder = fr_root:AddChild(Widget("ConstantMindFrontier_" .. i))
            holder:SetClickable(false)
            local arrow = holder:AddChild(Image("images/ui.xml", "scroll_arrow.tex"))
            arrow:SetScale(0.28, 0.28, 1)
            arrow:SetTint(0.96, 0.78, 0.24, 0.95)
            arrow:SetClickable(false)
            holder:Hide()
            mstate.frontier_pool[i] = {root = holder, arrow = arrow}
        end

        -- Docked Collapsible Biome & POI Picker Drawer on MapScreen left edge.
        local drawer = scr:AddChild(Widget("ConstantMindMapDrawer"))
        drawer:SetHAnchor(env.G.ANCHOR_LEFT or 1)
        drawer:SetVAnchor(env.G.ANCHOR_TOP or 1)
        drawer:SetScaleMode(env.G.SCALEMODE_PROPORTIONAL or 2)
        drawer:SetPosition(132, -52, 0)
        register_ui_root(drawer)
        mstate.drawer = drawer

        local panel_bg = drawer:AddChild(Image("images/global.xml", "square.tex"))
        panel_bg:SetSize(232, 348)
        panel_bg:SetPosition(0, -158, 0)
        panel_bg:SetTint(0.09, 0.08, 0.07, 0.90)
        mstate.panel_bg = panel_bg

        local header_bg = drawer:AddChild(Image("images/global.xml", "square.tex"))
        header_bg:SetSize(232, 34)
        header_bg:SetPosition(0, 0, 0)
        header_bg:SetTint(0.18, 0.14, 0.10, 0.96)

        local title = drawer:AddChild(Text(font, 23, "Map Oracle"))
        title:SetPosition(-36, 0, 0)
        title:SetColour(0.96, 0.85, 0.55, 1)
        mstate.title = title

        local status_txt = drawer:AddChild(Text(font, 18, ""))
        status_txt:SetPosition(0, -28, 0)
        status_txt:SetColour(0.82, 0.80, 0.72, 1)
        mstate.status_txt = status_txt

        local body = drawer:AddChild(Widget("ConstantMindDrawerBody"))
        mstate.body = body

        local function set_btn_tint(btn, r, g, b, a)
            if not btn then return end
            if btn.SetImageNormalColour then btn:SetImageNormalColour(r, g, b, a) end
            if btn.SetImageFocusColour then
                btn:SetImageFocusColour(H.clamp(r + 0.08, 0, 1), H.clamp(g + 0.08, 0, 1), H.clamp(b + 0.08, 0, 1), a)
            end
            if btn.image and btn.image.SetTint then btn.image:SetTint(r, g, b, a) end
        end

        local function make_btn(parent, text, w, h, x, y, on_click)
            local btn
            if ok_b and ImageButton then
                btn = parent:AddChild(ImageButton("images/global.xml", "square.tex", "square.tex", "square.tex"))
                btn.scale_on_focus = false
                if btn.ForceImageSize then
                    btn:ForceImageSize(w, h)
                elseif btn.image and btn.image.SetSize then
                    btn.image:SetSize(w, h)
                end
                set_btn_tint(btn, 0.22, 0.19, 0.15, 0.94)
                btn:SetText(text)
                btn:SetFont(font)
                btn:SetTextSize(19)
                btn:SetTextColour(0.95, 0.92, 0.84, 1)
                btn:SetOnClick(on_click)
            else
                btn = parent:AddChild(Widget("Btn_" .. text))
                btn._on_click = on_click
            end
            btn:SetPosition(x, y, 0)
            return btn
        end

        local function refresh_drawer()
            local shard = current_shard() or "surface"
            local sel = ensure_selected_target(shard)
            local sc = H.CATALOG[shard] or H.CATALOG.surface
            local items = (st.drawer_tab == "biomes") and sc.biomes or sc.pois
            local total_pages = env.math.max(1, env.math.ceil(#items / H.DRAWER_PAGE_SIZE))
            if st.drawer_page > total_pages then st.drawer_page = total_pages end
            if st.drawer_page < 1 then st.drawer_page = 1 end

            if st.drawer_collapsed then
                body:Hide()
                panel_bg:SetSize(232, 34)
                panel_bg:SetPosition(0, 0, 0)
            else
                body:Show()
                panel_bg:SetSize(232, 348)
                panel_bg:SetPosition(0, -158, 0)
            end

            local st_info = oracle.get_state()
            local status_str
            if not st.overlay_visible then
                status_str = "Overlay hidden (N to show)"
            elseif st_info.completed then
                status_str = st_info.selected_label .. " — Found!"
            elseif st_info.running and st_info.backend ~= "full" then
                status_str = "Analyzing fog..."
            elseif st_info.revealed_tiles < 8 then
                status_str = "Explore to analyze (" .. env.tostring(st_info.revealed_tiles) .. " tiles)"
            elseif st.latest_result and st.latest_result.predictions and st.latest_result.predictions[sel] then
                local mp = st.latest_result.predictions[sel].max_fog_prob or 0
                status_str = env.string.format("%s: %d%% peak", st_info.selected_label, env.math.floor(mp * 100 + 0.5))
            elseif H.client_channel_for(shard, sel, env.ipairs) == nil and st_info.backend ~= "full" then
                status_str = st_info.selected_label .. " (HD model)"
            else
                status_str = st_info.selected_label .. " (ready)"
            end
            status_txt:SetString((st_info.backend == "full" and "HD  " or "") .. status_str)

            local start_idx = (st.drawer_page - 1) * H.DRAWER_PAGE_SIZE + 1
            for row_i = 1, H.DRAWER_PAGE_SIZE do
                local row = mstate.rows[row_i]
                local entry = items[start_idx + row_i - 1]
                if entry then
                    row.entry = entry
                    local is_sel = (entry.channel == sel)
                    local is_seen = st.witnessed[entry.channel] ~= nil
                    local is_done = is_seen and entry.unique == true
                    local tag = is_done and " [Found]" or (is_seen and " [Seen]" or "")
                    if row.btn.SetText then row.btn:SetText(entry.label .. tag) end
                    if is_sel then
                        set_btn_tint(row.btn, 0.54, 0.38, 0.12, 0.98)
                    elseif is_done then
                        set_btn_tint(row.btn, 0.16, 0.30, 0.20, 0.90)
                    elseif is_seen then
                        set_btn_tint(row.btn, 0.24, 0.26, 0.16, 0.90)
                    else
                        set_btn_tint(row.btn, 0.18, 0.16, 0.14, 0.90)
                    end
                    row.btn:Show()
                else
                    row.entry = nil
                    row.btn:Hide()
                end
            end
            if mstate.page_lbl then
                mstate.page_lbl:SetString(env.tostring(st.drawer_page) .. " / " .. env.tostring(total_pages))
            end
        end

        mstate.collapse_btn = make_btn(drawer, "-", 26, 24, 96, 0, function()
            st.drawer_collapsed = not st.drawer_collapsed
            if mstate.collapse_btn.SetText then
                mstate.collapse_btn:SetText(st.drawer_collapsed and "+" or "-")
            end
            refresh_drawer()
        end)

        mstate.vis_btn = make_btn(drawer, "On", 38, 24, 60, 0, function()
            oracle.toggle_overlay()
            if mstate.vis_btn.SetText then
                mstate.vis_btn:SetText(st.overlay_visible and "On" or "Off")
            end
            refresh_drawer()
        end)

        mstate.tab_pois = make_btn(body, "POIs", 102, 24, -54, -54, function()
            st.drawer_tab = "pois"
            st.drawer_page = 1
            refresh_drawer()
        end)
        mstate.tab_biomes = make_btn(body, "Biomes", 102, 24, 54, -54, function()
            st.drawer_tab = "biomes"
            st.drawer_page = 1
            refresh_drawer()
        end)

        for row_i = 1, H.DRAWER_PAGE_SIZE do
            local y = -84 - (row_i - 1) * 24
            local row = {entry = nil}
            row.btn = make_btn(body, "", 212, 22, 0, y, function()
                if row.entry then
                    oracle.set_selected_target(row.entry.channel)
                    refresh_drawer()
                end
            end)
            mstate.rows[row_i] = row
        end

        mstate.prev_btn = make_btn(body, "<", 42, 22, -74, -308, function()
            if st.drawer_page > 1 then
                st.drawer_page = st.drawer_page - 1
                refresh_drawer()
            end
        end)
        mstate.page_lbl = body:AddChild(Text(font, 15, "1 / 1"))
        mstate.page_lbl:SetPosition(0, -308, 0)
        mstate.page_lbl:SetColour(0.88, 0.85, 0.78, 1)
        mstate.next_btn = make_btn(body, ">", 42, 22, 74, -308, function()
            local shard = current_shard() or "surface"
            local sc = H.CATALOG[shard] or H.CATALOG.surface
            local items = (st.drawer_tab == "biomes") and sc.biomes or sc.pois
            local total_pages = env.math.max(1, env.math.ceil(#items / H.DRAWER_PAGE_SIZE))
            if st.drawer_page < total_pages then
                st.drawer_page = st.drawer_page + 1
                refresh_drawer()
            end
        end)

        -- Capture scroll-wheel on drawer hover (both CONTROL_MAP_ZOOM_IN/OUT and CONTROL_ZOOM_IN/OUT
        -- plus mouse wheel) with a 50 ms debounce so a single wheel notch firing both handlers
        -- never double-steps two pages!
        local last_scroll_at = -100
        local function scroll_drawer(dir)
            local rt = (env.G and env.G.walltime and env.G.walltime()) or now_time()
            if (rt - last_scroll_at) < 0.05 then return end
            last_scroll_at = rt
            local shard = current_shard() or "surface"
            local sc = H.CATALOG[shard] or H.CATALOG.surface
            local items = (st.drawer_tab == "biomes") and sc.biomes or sc.pois
            local total_pages = env.math.max(1, env.math.ceil(#items / H.DRAWER_PAGE_SIZE))
            if dir < 0 and st.drawer_page > 1 then
                st.drawer_page = st.drawer_page - 1
                refresh_drawer()
            elseif dir > 0 and st.drawer_page < total_pages then
                st.drawer_page = st.drawer_page + 1
                refresh_drawer()
            end
        end
        local orig_drawer_control = drawer.OnControl
        drawer.OnControl = function(self, control, down)
            if self.focus and down then
                local c_mzi = env.G.CONTROL_MAP_ZOOM_IN or 60
                local c_mzo = env.G.CONTROL_MAP_ZOOM_OUT or 61
                local c_zi = env.G.CONTROL_ZOOM_IN or 9
                local c_zo = env.G.CONTROL_ZOOM_OUT or 10
                if control == c_mzi or control == c_zi then
                    scroll_drawer(-1)
                    return true
                elseif control == c_mzo or control == c_zo then
                    scroll_drawer(1)
                    return true
                end
            end
            if orig_drawer_control then return orig_drawer_control(self, control, down) end
            return false
        end
        local orig_drawer_mouse = drawer.OnMouseButton
        drawer.OnMouseButton = function(self, button, down, x, y)
            if self.focus and down then
                local b_up = env.G.MOUSEBUTTON_SCROLLUP or 1003
                local b_dn = env.G.MOUSEBUTTON_SCROLLDOWN or 1004
                if button == b_up then scroll_drawer(-1); return true end
                if button == b_dn then scroll_drawer(1); return true end
            end
            if orig_drawer_mouse then return orig_drawer_mouse(self, button, down, x, y) end
            return false
        end

        function mstate.apply_visibility()
            if st.overlay_visible then
                overlay:Show()
            else
                overlay:Hide()
            end
            if mstate.vis_btn and mstate.vis_btn.SetText then
                mstate.vis_btn:SetText(st.overlay_visible and "On" or "Off")
            end
        end

        local function refresh_overlay()
            mstate.apply_visibility()
            if not st.overlay_visible then
                refresh_drawer()
                return
            end
            local mm = env.G.TheWorld and env.G.TheWorld.minimap and env.G.TheWorld.minimap.MiniMap
            local sim = env.G.TheSim
            if not (mm and mm.WorldPosToMapPos and sim and sim.GetScreenSize) then return end
            local shard = current_shard()
            if not shard then return end
            local sel = ensure_selected_target(shard)
            local scrn_w, scrn_h = sim:GetScreenSize()
            local half_w, half_h = (scrn_w or 1280) * 0.5, (scrn_h or 720) * 0.5

            -- Probe 3 points once per refresh for exact camera-heading-proof pixel basis!
            local cx = st.last_player and st.last_player.x or 0
            local cz = st.last_player and st.last_player.z or 0
            local mx0, my0 = mm:WorldPosToMapPos(cx, cz, 0)
            local mxx, myx = mm:WorldPosToMapPos(cx + 32, cz, 0)
            local mxz, myz = mm:WorldPosToMapPos(cx, cz + 32, 0)
            if not (mx0 and mxx and mxz) then return end
            local vx_x, vx_y = (mxx - mx0) * half_w, (myx - my0) * half_h
            local vz_x, vz_y = (mxz - mx0) * half_w, (myz - my0) * half_h
            local cw = env.math.sqrt(vx_x * vx_x + vx_y * vx_y) * 1.04
            local ch = env.math.sqrt(vz_x * vz_x + vz_y * vz_y) * 1.04
            if cw < 2 then cw = 2 end
            if ch < 2 then ch = 2 end
            local atan2_fn = env.math.atan2 or env.math.atan
            local cell_rot = -env.math.deg(atan2_fn(vx_y, vx_x))

            ensure_heatmap_fresh(shard, sel)
            local opacity = H.clamp(pref_get("map_heatmap_opacity", 0.45) or 0.45, 0.10, 0.45)
            local inv_max = st.heat_max_p > 1e-4 and (1.0 / st.heat_max_p) or 1.0
            local hide_fog = is_completed_unique(shard, sel)
            local n_heat = hide_fog and 0 or st.heat_count
            local player = env.G.ThePlayer
            local can_see_mm = player and player:IsValid() and player.CanSeePointOnMiniMap or nil

            for i = 1, H.HEAT_POOL_SIZE do
                local cell = mstate.heat_pool[i]
                if i <= n_heat then
                    local hxi, hzi = st.heat_x[i], st.heat_z[i]
                    local revealed_now = can_see_mm ~= nil and player:CanSeePointOnMiniMap(hxi, 0, hzi) == true
                    local um, vm = nil, nil
                    if not revealed_now then
                        um, vm = mm:WorldPosToMapPos(hxi, hzi, 0)
                    end
                    if um and vm then
                        cell:SetPosition(um * half_w, vm * half_h, 0)
                        cell:SetSize(cw, ch)
                        cell:SetRotation(cell_rot)
                        local r, g, b, a = H.heat_color(st.heat_p[i] * inv_max, opacity)
                        cell:SetTint(r, g, b, a)
                        cell:Show()
                    else
                        cell:Hide()
                    end
                else
                    cell:Hide()
                end
            end

            -- Top-K POI cluster pins.
            local pred = (not hide_fog) and st.latest_result and st.latest_result.shard == shard
                and st.latest_result.predictions and st.latest_result.predictions[sel] or nil
            local peaks = pred and pred.peaks or nil
            local cursor = 1
            for i = 1, H.PEAK_POOL_SIZE do
                local pin = mstate.peak_pool[i]
                local pk = nil
                while not pk and peaks and cursor <= #peaks do
                    local candidate = peaks[cursor]
                    cursor = cursor + 1
                    if candidate.x and candidate.z and (not can_see_mm or not player:CanSeePointOnMiniMap(candidate.x, 0, candidate.z)) then
                        pk = candidate
                    end
                end
                if pk and pk.x and pk.z then
                    local um, vm = mm:WorldPosToMapPos(pk.x, pk.z, 0)
                    if um and vm then
                        pin.root:SetPosition(um * half_w, vm * half_h, 0)
                        pin.lbl:SetString(env.tostring(env.math.floor((pk.probability or 0) * 100 + 0.5)) .. "%")
                        pin.root:Show()
                    else
                        pin.root:Hide()
                    end
                else
                    pin.root:Hide()
                end
            end

            -- Top-3 ranked frontier chevrons (enforcing >= 16u world spacing to prevent overlap).
            local frontiers = pred and pred.ranked_frontiers or nil
            local kept_x, kept_z, shown_fr = {}, {}, 0
            if frontiers then
                for k = 1, #frontiers do
                    if shown_fr >= H.FRONTIER_POOL_SIZE then break end
                    local fr = frontiers[k]
                    if fr and fr.x and fr.z then
                        local too_close = false
                        for j = 1, shown_fr do
                            local dxf = fr.x - kept_x[j]
                            local dzf = fr.z - kept_z[j]
                            if (dxf * dxf + dzf * dzf) < 256.0 then
                                too_close = true
                                break
                            end
                        end
                        if not too_close then
                            local um, vm = mm:WorldPosToMapPos(fr.x, fr.z, 0)
                            if um and vm then
                                shown_fr = shown_fr + 1
                                kept_x[shown_fr], kept_z[shown_fr] = fr.x, fr.z
                                local frw = mstate.frontier_pool[shown_fr]
                                local fx, fy = um * half_w, vm * half_h
                                frw.root:SetPosition(fx, fy, 0)
                                local target_pt = fr.target_peak_world
                                if target_pt and target_pt.x and target_pt.z then
                                    local tm, tn = mm:WorldPosToMapPos(target_pt.x, target_pt.z, 0)
                                    if tm and tn then
                                        local dx = tm * half_w - fx
                                        local dy = tn * half_h - fy
                                        frw.arrow:SetRotation(-env.math.deg(atan2_fn(dy, dx)))
                                    end
                                end
                                frw.root:Show()
                            end
                        end
                    end
                end
            end
            for i = shown_fr + 1, H.FRONTIER_POOL_SIZE do
                mstate.frontier_pool[i].root:Hide()
            end

            mstate.last_seq = st.latest_result_seq
            mstate.last_sel = sel
            mstate.dirty = false
            refresh_drawer()
        end

        -- Trigger immediate local survey & prediction on MapScreen open!
        st.last_survey_at = -100
        oracle.tick_standalone_survey()
        maybe_start_inference(true)
        refresh_overlay()

        local orig_update = scr.OnUpdate
        scr.OnUpdate = function(self, dt)
            if orig_update then
                local inp = env.G and env.G.TheInput
                if drawer.focus and inp and inp.IsControlPressed then
                    -- MapScreen:OnUpdate polls IsControlPressed(CONTROL_MAP_ZOOM_IN/OUT) directly;
                    -- suppress map zoom cleanly while the pointer hovers the drawer!
                    local saved_icp = inp.IsControlPressed
                    local c_mzi = env.G.CONTROL_MAP_ZOOM_IN or 60
                    local c_mzo = env.G.CONTROL_MAP_ZOOM_OUT or 61
                    inp.IsControlPressed = function(this, ctrl, ...)
                        if ctrl == c_mzi or ctrl == c_mzo then return false end
                        return saved_icp(this, ctrl, ...)
                    end
                    env.pcall(orig_update, self, dt)
                    inp.IsControlPressed = saved_icp
                else
                    orig_update(self, dt)
                end
            end
            -- Allow sliced inference to finish even while MapScreen autopauses solo play!
            if hooks.tick_map_slice then hooks.tick_map_slice(2.0) end
            local mm = env.G.TheWorld and env.G.TheWorld.minimap and env.G.TheWorld.minimap.MiniMap
            local zoom = (self.minimap and self.minimap.GetZoom and self.minimap:GetZoom()) or 1
            local mx, my = 0, 0
            if mm and mm.WorldPosToMapPos then
                mx, my = mm:WorldPosToMapPos(0, 0, 0)
                mx, my = mx or 0, my or 0
            end
            local dec_dirty = self.decorationdata and self.decorationdata.dirty == true
            if mstate.dirty or dec_dirty or zoom ~= mstate.last_zoom
                or env.math.abs(mx - mstate.last_mx) > 1e-4 or env.math.abs(my - mstate.last_my) > 1e-4
                or mstate.last_seq ~= st.latest_result_seq or mstate.last_sel ~= st.selected_target then
                mstate.last_zoom = zoom
                mstate.last_mx = mx
                mstate.last_my = my
                refresh_overlay()
            end
        end

        local orig_destroy = scr.OnDestroy
        scr.OnDestroy = function(self)
            unregister_ui_root(drawer)
            if st.mapscreen_state == mstate then st.mapscreen_state = nil end
            if orig_destroy then return orig_destroy(self) end
        end
    end

    -- -----------------------------------------------------------------------
    -- HUD Screen-Edge Frontier Compass Arrow + Optional Corner Minimap
    -- -----------------------------------------------------------------------
    function oracle.attach_hud(hud)
        if not hud or not env.require then return end
        local ok_w, Widget = env.pcall(env.require, "widgets/widget")
        local ok_i, Image = env.pcall(env.require, "widgets/image")
        local ok_t, Text = env.pcall(env.require, "widgets/text")
        if not (ok_w and ok_i and ok_t) then return end

        local font = env.G.UIFONT or env.G.BODYTEXTFONT or "talkingfont"
        -- Screen-edge directional compass widget (unanchored raw pixels for GetIndicatorLocationAndAngle / GetScreenPos).
        local compass = hud:AddChild(Widget("ConstantMindCompass"))
        compass:SetClickable(false)
        local c_border = compass:AddChild(Image("images/global.xml", "square.tex"))
        c_border:SetSize(158, 32)
        c_border:SetTint(0.86, 0.66, 0.22, 0.90)
        c_border:SetClickable(false)
        local c_bg = compass:AddChild(Image("images/global.xml", "square.tex"))
        c_bg:SetSize(154, 28)
        c_bg:SetTint(0.10, 0.09, 0.07, 0.92)
        c_bg:SetClickable(false)
        local c_arrow = compass:AddChild(Image("images/ui.xml", "scroll_arrow.tex"))
        c_arrow:SetPosition(-58, 0, 0)
        c_arrow:SetScale(0.46, 0.46, 1)
        c_arrow:SetTint(0.95, 0.78, 0.24, 1)
        c_arrow:SetClickable(false)
        local c_lbl = compass:AddChild(Text(font, 20, ""))
        c_lbl:SetPosition(12, 0, 0)
        c_lbl:SetColour(0.98, 0.93, 0.76, 1)
        compass:Hide()
        st.compass_widget = {root = compass, arrow = c_arrow, lbl = c_lbl, bg = c_bg}
        if hud.controls then
            oracle.attach_controls(hud.controls, hud)
        end
    end

    -- Attach corner minimap onto `controls.bottomright_root` once `PlayerHud:SetMainCharacter` creates `controls`!
    function oracle.attach_controls(controls, hud)
        if not controls or not env.require then return end
        if st.corner_minimap and st.corner_minimap.controls == controls then return end
        local ok_w, Widget = env.pcall(env.require, "widgets/widget")
        local ok_i, Image = env.pcall(env.require, "widgets/image")
        if not (ok_w and ok_i) then return end
        if st.corner_minimap and st.corner_minimap.root then
            unregister_ui_root(st.corner_minimap.root)
        end
        -- Optional Corner HUD Minimap ("ConstantMindMiniMap", NEVER "MapWidget"!), positioned above vanilla mapcontrols.
        local parent_root = controls.bottomright_root or hud
        if not parent_root then return end
        local cmm = parent_root:AddChild(Widget("ConstantMindMiniMap"))
        cmm:SetPosition(-118, 225, 0)
        local frame = cmm:AddChild(Image("images/global.xml", "square.tex"))
        frame:SetSize(192, 192)
        frame:SetTint(0.08, 0.07, 0.06, 0.86)
        local map_img = cmm:AddChild(Image("images/global.xml", "square.tex"))
        map_img:SetSize(184, 184)
        local dot = cmm:AddChild(Image("images/global.xml", "square.tex"))
        dot:SetSize(6, 6)
        dot:SetTint(0.95, 0.78, 0.24, 1)
        dot:Hide()
        cmm:Hide()
        register_ui_root(cmm)
        st.corner_minimap = {root = cmm, img = map_img, dot = dot, bound = false, controls = controls}
    end

    function oracle.update_hud(hud)
        if not hud then return end
        local player = env.G.ThePlayer
        local sim = env.G.TheSim
        local shard = current_shard()
        local sel = shard and ensure_selected_target(shard) or nil

        local px, pz = nil, nil
        if player and player:IsValid() and player.Transform then
            local _py
            px, _py, pz = player.Transform:GetWorldPosition()
        end

        -- 1. Update screen-edge frontier compass arrow.
        local cw = st.compass_widget
        if cw then
            local show_arrow = pref_get("map_compass_arrow", true) ~= false
                and px ~= nil and pz ~= nil
                and not (hud.IsMapScreenOpen and hud:IsMapScreenOpen())
            local tx, tz = nil, nil
            if show_arrow and shard and sel then
                tx, tz = best_guidance_point(shard, sel, px, pz, player)
            end
            if show_arrow and tx and tz and sim and sim.GetScreenSize then
                local scrn_w, scrn_h = sim:GetScreenSize()
                scrn_w, scrn_h = scrn_w or 1280, scrn_h or 720
                local dist = env.math.floor(env.math.sqrt((tx - px) ^ 2 + (tz - pz) ^ 2) + 0.5)
                local entry = H.find_entry(shard, sel, env.ipairs)
                local label = (entry and entry.label or sel) .. " " .. env.tostring(dist) .. "m"
                cw.lbl:SetString(label)

                local function place_compass(rx, ry)
                    local cx = H.clamp(rx, 104, scrn_w - 104)
                    local cy = H.clamp(ry, 56, scrn_h - 68)
                    -- Clear top-left GiftItemToast / gift box icon region.
                    if cx < 215 and cy > (scrn_h - 135) then
                        cx = 215
                    end
                    cw.root:SetPosition(cx, cy, 0)
                end

                local sx, sy = nil, nil
                if sim.GetScreenPos then
                    sx, sy = sim:GetScreenPos(tx, 0, tz)
                end
                local on_screen = sx and sy and sx >= 96 and sx <= (scrn_w - 96) and sy >= 64 and sy <= (scrn_h - 68)
                if on_screen then
                    place_compass(sx, sy + 28)
                    cw.arrow:SetRotation(90) -- point down onto visible target
                elseif env.G.GetIndicatorLocationAndAngle then
                    -- GetIndicatorLocationAndAngle expects widget half-extents (w, h), NOT full screen size!
                    local ix, iy, iang = env.G.GetIndicatorLocationAndAngle(player, tx, tz, 92, 44)
                    if ix and iy then
                        place_compass(ix, iy)
                        cw.arrow:SetRotation((iang or 0) + 45)
                    end
                elseif env.G.TheCamera and env.G.TheCamera.GetRightVec and env.G.TheCamera.GetDownVec then
                    local right = env.G.TheCamera:GetRightVec()
                    local down = env.G.TheCamera:GetDownVec()
                    local dx, dz = tx - px, tz - pz
                    local vx = dx * right.x + dz * right.z
                    local vy = -(dx * down.x + dz * down.z)
                    local mag = env.math.sqrt(vx * vx + vy * vy)
                    if mag > 1e-4 then
                        local nx, ny = vx / mag, vy / mag
                        place_compass(
                            scrn_w * 0.5 + nx * (scrn_w * 0.42),
                            scrn_h * 0.5 + ny * (scrn_h * 0.40)
                        )
                        local atan2_fn = env.math.atan2 or env.math.atan
                        cw.arrow:SetRotation(-env.math.deg(atan2_fn(ny, nx)))
                    end
                end
                cw.root:Show()
            else
                cw.root:Hide()
            end
        end

        -- 2. Optional Corner HUD Minimap (all 4 Klei singleton MiniMap safeguards!).
        local cmm = st.corner_minimap
        if cmm then
            local want = pref_get("map_corner_minimap", false) == true
            local other_mod = hud.controls and hud.controls.minimap_small ~= nil
            local fe = env.G.TheFrontEnd
            local map_open = (hud.IsMapScreenOpen and hud:IsMapScreenOpen())
                or (fe and fe.GetOpenScreenOfType and fe:GetOpenScreenOfType("MapScreen") ~= nil)
            local mm = env.G.TheWorld and env.G.TheWorld.minimap and env.G.TheWorld.minimap.MiniMap

            if not want or other_mod or not mm then
                st.corner_minimap_yielded = other_mod
                if cmm.bound and not map_open and mm and mm.IsVisible and mm:IsVisible() then
                    mm:ToggleVisibility()
                end
                cmm.bound = false
                cmm.root:Hide()
            elseif map_open then
                -- Yield cleanly while full-screen MapScreen owns the singleton MiniMap.
                st.corner_minimap_was_open = true
                cmm.root:Hide()
            else
                if (not cmm.bound) or st.corner_minimap_was_open then
                    if mm.IsVisible and not mm:IsVisible() then
                        mm:ToggleVisibility()
                    end
                    if mm.GetTextureHandle and cmm.img.inst and cmm.img.inst.ImageWidget
                        and cmm.img.inst.ImageWidget.SetTextureHandle then
                        local handle = mm:GetTextureHandle()
                        if handle then
                            cmm.img.inst.ImageWidget:SetTextureHandle(handle)
                            if cmm.img.SetSize then cmm.img:SetSize(184, 184) end
                            if env.G.BLENDMODE and env.G.BLENDMODE.Additive and cmm.img.SetBlendMode then
                                cmm.img:SetBlendMode(env.G.BLENDMODE.Additive)
                            end
                        end
                    end
                    if mm.ResetOffset then mm:ResetOffset() end
                    if mm.Zoom and mm.GetZoom then
                        local cur_z = mm:GetZoom() or 1
                        mm:Zoom(st.corner_zoom - cur_z)
                    end
                    cmm.bound = true
                    st.corner_minimap_was_open = false
                end
                cmm.root:Show()
                -- Show guidance dot on corner minimap when available.
                local tx, tz = nil, nil
                if shard and sel then tx, tz = best_guidance_point(shard, sel, px, pz, player) end
                if tx and tz and mm.WorldPosToMapPos then
                    local um, vm = mm:WorldPosToMapPos(tx, tz, 0)
                    if um and vm then
                        cmm.dot:SetPosition(H.clamp(um * 84, -84, 84), H.clamp(vm * 84, -84, 84), 0)
                        cmm.dot:Show()
                    else
                        cmm.dot:Hide()
                    end
                else
                    cmm.dot:Hide()
                end
            end
        end
    end

    function oracle.is_corner_minimap_yielded()
        return st.corner_minimap_yielded == true
    end

    return oracle
end

-- Safe export for DST `CreateEnvironment` (`{GLOBAL=G}`), `strict.lua`, `modimport`, & Lua 5.3.
if _getfenv and _rawset and _pcall then
    local ok_e, cur_env = _pcall(function() return _getfenv(1) end)
    if ok_e and _type(cur_env) == "table" then _rawset(cur_env, "DST_MCP_UiMapOracle", M) end
else
    local ok_w = _pcall and _pcall(function() DST_MCP_UiMapOracle = M end)
    if not ok_w and _rawset and _type(_G0) == "table" then _rawset(_G0, "DST_MCP_UiMapOracle", M) end
end
return M
