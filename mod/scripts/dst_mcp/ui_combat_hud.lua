-- Constant Mind — Pure-Lua Combat & Miniboss HUD, Keybinds & Quick Settings (`DST_MCP_UiCombatHud`).
-- Provides:
--   1. Persistent user preferences layered over `GetModConfigData` via
--      `TheSim:GetPersistentString("constant_mind_prefs")` / `SetPersistentString`.
--   2. Compact, draggable, collapsible top-right HUD pill with solid color-coded
--      status badges (OFF slate, PASSIVE GUARD amber, FIGHT crimson, MINIBOSS gold,
--      EVADE teal — NO flashing text, NO technical Hz jargon!).
--   3. Solid-colored world target ring on active combat / miniboss targets.
--   4. Single `TheInput:AddKeyHandler` dispatcher with safe DST input guards
--      (`ActiveScreen == hud and not hud:HasInputFocus()` for gameplay;
--       `hud:IsMapScreenOpen() and textProcessorWidget == nil` for MapScreen).
--   5. Quick Settings & Click-to-Rebind Modal (`O` by default) using native
--      `STRINGS.UI.CONTROLSSCREEN.INPUTS[1][key]` labels + Reset to Defaults.
-- 100% DST Client Mod Sandbox & `strict.lua` safe (all stdlib bound from GLOBAL).

local _RG = rawget
local _G0 = _RG and (_RG(_G, "GLOBAL") or _G) or GLOBAL
local _rawget = _RG or (_G0 and _G0.rawget)
local _rawset = _G0 and _G0.rawset
local _pcall = _G0 and _G0.pcall
local _type = _G0 and _G0.type
local _getfenv = _G0 and _G0.getfenv

local M = {}

local PREFS_FILE = "constant_mind_prefs"

local DEFAULT_PREFS = {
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
    key_settings = 111,      -- KEY_O
    key_fight = 114,         -- KEY_R
    key_clear = 118,         -- KEY_V
    key_evade = 120,         -- KEY_X
    key_passive_guard = 107, -- KEY_K
    key_map_overlay = 110,   -- KEY_N
    hud_collapsed = false,
    hud_pos_x = -290,
    hud_pos_y = -32,
}

local KEY_SLOTS = {
    {pref = "key_settings", label = "Quick Settings"},
    {pref = "key_fight", label = "Fight / Miniboss"},
    {pref = "key_clear", label = "Clear Hostiles"},
    {pref = "key_evade", label = "Evade"},
    {pref = "key_passive_guard", label = "Passive Guard"},
    {pref = "key_map_overlay", label = "Map Overlay (Map)"},
}

-- Solid color-coded pill themes (NO flashing!).
local STATE_THEMES = {
    off = {label = "OFF", r = 0.28, g = 0.33, b = 0.40, a = 0.94, tr = 0.88, tg = 0.90, tb = 0.94},
    map_only = {label = "MAP ORACLE", r = 0.26, g = 0.32, b = 0.38, a = 0.94, tr = 0.94, tg = 0.88, tb = 0.72},
    passive_guard = {label = "PASSIVE GUARD", r = 0.76, g = 0.52, b = 0.12, a = 0.96, tr = 1.0, tg = 0.97, tb = 0.88},
    fight = {label = "FIGHT", r = 0.76, g = 0.18, b = 0.18, a = 0.96, tr = 1.0, tg = 0.94, tb = 0.94},
    miniboss = {label = "MINIBOSS", r = 0.84, g = 0.64, b = 0.12, a = 0.96, tr = 1.0, tg = 0.98, tb = 0.86},
    evade = {label = "EVADE", r = 0.12, g = 0.58, b = 0.60, a = 0.96, tr = 0.94, tg = 1.0, tb = 1.0},
}

local OPACITY_CHOICES = {0.25, 0.45, 0.60, 0.75}

-- Reserved movement, camera, action, & inventory keys rejected during click-to-rebind.
local RESERVED_KEYS = {
    [119] = true, [97] = true, [115] = true, [100] = true, -- W A S D
    [9] = true,   [32] = true,                             -- TAB, SPACE
    [48] = true,  [49] = true, [50] = true, [51] = true, [52] = true, -- 0..4
    [53] = true,  [54] = true, [55] = true, [56] = true, [57] = true, -- 5..9
}

local MODIFIER_KEYS = {
    [303] = true, [304] = true, [305] = true, [306] = true, [307] = true, [308] = true, -- Shift/Ctrl/Alt
}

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
        json = getg("json"),
        require = getg("require"),
    }
end

local function key_label(G, code, env)
    if code == false or code == nil then return "Unbound" end
    local strings = G and G.STRINGS
    if strings and strings.UI and strings.UI.CONTROLSSCREEN and strings.UI.CONTROLSSCREEN.INPUTS
        and strings.UI.CONTROLSSCREEN.INPUTS[1] and strings.UI.CONTROLSSCREEN.INPUTS[1][code] then
        return env.tostring(strings.UI.CONTROLSSCREEN.INPUTS[1][code])
    end
    if env.type(code) == "number" then
        if code >= 97 and code <= 122 then return env.string.char(code - 32) end
        if code >= 48 and code <= 57 then return env.string.char(code) end
        if code >= 282 and code <= 296 then return "F" .. env.tostring(code - 281) end
    end
    return "Key " .. env.tostring(code)
end

local H = {
    PREFS_FILE = PREFS_FILE,
    DEFAULT_PREFS = DEFAULT_PREFS,
    KEY_SLOTS = KEY_SLOTS,
    STATE_THEMES = STATE_THEMES,
    OPACITY_CHOICES = OPACITY_CHOICES,
    RESERVED_KEYS = RESERVED_KEYS,
    MODIFIER_KEYS = MODIFIER_KEYS,
    resolve_env = resolve_env,
    key_label = key_label,
}

M.DEFAULT_PREFS = DEFAULT_PREFS
M.KEY_SLOTS = KEY_SLOTS
M.STATE_THEMES = STATE_THEMES

function M.new(G, hooks)
    local env = H.resolve_env(G)
    hooks = hooks or {}

    local st = {
        env = env,
        hooks = hooks,
        defaults = {},
        overrides = {},
        ui_roots = {},
        hud = nil,
        pill = nil,
        ring = nil,
        modal = nil,
        key_handler = nil,
        dragging = false,
        drag_origin_mx = 0,
        drag_origin_my = 0,
        drag_origin_x = -290,
        drag_origin_y = -32,
        modal_toggle_at = -100,
        last_theme_key = nil,
        last_status_note = "",
    }

    local function rt_now()
        if env.G and env.G.walltime then return env.G.walltime() end
        if env.G and env.G.GetStaticTime then return env.G.GetStaticTime() end
        return 0
    end

    local function set_btn_tint(btn, r, g, b, a)
        if not btn then return end
        local function cl(v) return v > 1 and 1 or (v < 0 and 0 or v) end
        if btn.SetImageNormalColour then btn:SetImageNormalColour(r, g, b, a) end
        if btn.SetImageFocusColour then btn:SetImageFocusColour(cl(r + 0.08), cl(g + 0.08), cl(b + 0.08), a) end
        if btn.image and btn.image.SetTint then btn.image:SetTint(r, g, b, a) end
    end

    -- Read modinfo defaults via GetModConfigData (if available).
    for k, dv in env.pairs(H.DEFAULT_PREFS) do
        local cv = nil
        if hooks.get_mod_config then
            local ok, v = env.pcall(hooks.get_mod_config, k)
            if ok and v ~= nil then cv = v end
        end
        if cv ~= nil then
            st.defaults[k] = cv
        else
            st.defaults[k] = dv
        end
    end

    local ui = {}

    function ui.pref_get(k)
        if k == "mod_profile" and hooks.manual_recording and hooks.manual_recording() then return "map_only" end
        if st.overrides[k] ~= nil then
            if st.overrides[k] == "__UNBOUND__" then return false end
            return st.overrides[k]
        end
        return st.defaults[k]
    end

    function ui.save_prefs()
        local sim = env.G and env.G.TheSim
        local json = env.json
        if not (sim and sim.SetPersistentString and json) then return false end
        local encode = json.encode_compliant or json.encode
        if not encode then return false end
        local ok, payload = env.pcall(encode, st.overrides)
        if not ok or env.type(payload) ~= "string" then return false end
        env.pcall(sim.SetPersistentString, sim, H.PREFS_FILE, payload, false)
        return true
    end

    function ui.load_prefs(on_loaded)
        local sim = env.G and env.G.TheSim
        local json = env.json
        if not (sim and sim.GetPersistentString and json and json.decode) then
            if on_loaded then on_loaded() end
            return false
        end
        env.pcall(sim.GetPersistentString, sim, H.PREFS_FILE, function(load_ok, raw)
            if load_ok and env.type(raw) == "string" and #raw > 0 then
                local dok, decoded = env.pcall(json.decode, raw)
                if dok and env.type(decoded) == "table" then
                    st.overrides = decoded
                end
            end
            if hooks.on_prefs_changed then env.pcall(hooks.on_prefs_changed) end
            if on_loaded then env.pcall(on_loaded) end
        end)
        return true
    end

    function ui.pref_set(k, v)
        local def = st.defaults[k]
        if v == def then
            st.overrides[k] = nil
        elseif v == false and env.type(k) == "string" and env.string.sub(k, 1, 4) == "key_" then
            st.overrides[k] = "__UNBOUND__"
        else
            st.overrides[k] = v
        end
        ui.save_prefs()
        if hooks.on_prefs_changed then env.pcall(hooks.on_prefs_changed, k, v) end
    end

    function ui.reset_defaults()
        st.overrides = {}
        ui.save_prefs()
        if hooks.on_prefs_changed then env.pcall(hooks.on_prefs_changed, "reset", true) end
        ui.refresh_hud()
    end

    function ui.get_key_label(code)
        return H.key_label(env.G, code, env)
    end

    function ui.register_ui_root(widget)
        if widget then st.ui_roots[widget] = true end
    end

    function ui.unregister_ui_root(widget)
        if widget then st.ui_roots[widget] = nil end
    end

    -- Takeover whitelist check used by modmain's `over_mod_ui()`.
    function ui.is_over_mod_ui(widget)
        local cur = widget
        while cur do
            if st.ui_roots[cur] then return true end
            cur = cur.parent
        end
        return false
    end

    -- Current solid pill state derived directly from local native_rl / boss_router.
    function ui.current_state_key()
        if ui.pref_get("mod_profile") == "map_only" then
            return "map_only"
        end
        if hooks.get_combat_ui_state then
            local cs = hooks.get_combat_ui_state()
            if cs then
                if cs.miniboss_active then return "miniboss" end
                if cs.combat_active then
                    if cs.mode == "evade_and_escape" then return "evade" end
                    return "fight"
                end
                if cs.passive_guard then return "passive_guard" end
            end
        end
        return "off"
    end

    -- -----------------------------------------------------------------------
    -- Gameplay Actions (Unified Fight/Miniboss, Clear, Evade, Passive Guard)
    -- -----------------------------------------------------------------------
    local function combat_opts()
        return {
            auto_switch = ui.pref_get("combat_boss_auto_switch") ~= false,
            allow_heal = ui.pref_get("combat_allow_heal") ~= false,
            allow_craft = ui.pref_get("combat_allow_craft") ~= false,
            allow_panflute = ui.pref_get("combat_allow_panflute") ~= false,
        }
    end

    function ui.trigger_fight()
        if ui.pref_get("mod_profile") == "map_only" then return false end
        local key = ui.current_state_key()
        if key == "fight" or key == "miniboss" then
            if hooks.stop_all_combat then hooks.stop_all_combat("toggled_off") end
            ui.refresh_hud()
            return true
        end
        local input = env.G and env.G.TheInput
        local hovered = input and input.GetWorldEntityUnderMouse and input:GetWorldEntityUnderMouse() or nil
        if hooks.dispatch_fight then
            hooks.dispatch_fight(hovered, combat_opts())
        end
        ui.refresh_hud()
        return true
    end

    function ui.trigger_clear()
        if ui.pref_get("mod_profile") == "map_only" then return false end
        local cs = hooks.get_combat_ui_state and hooks.get_combat_ui_state() or nil
        if cs and cs.combat_active and cs.mode == "clear_hostiles" then
            if hooks.stop_all_combat then hooks.stop_all_combat("toggled_off") end
            ui.refresh_hud()
            return true
        end
        if hooks.start_combat_mode then
            hooks.start_combat_mode("clear_hostiles", combat_opts())
        end
        ui.refresh_hud()
        return true
    end

    function ui.trigger_evade()
        if ui.pref_get("mod_profile") == "map_only" then return false end
        local cs = hooks.get_combat_ui_state and hooks.get_combat_ui_state() or nil
        if cs and cs.combat_active and cs.mode == "evade_and_escape" then
            if hooks.stop_all_combat then hooks.stop_all_combat("toggled_off") end
            ui.refresh_hud()
            return true
        end
        if hooks.start_combat_mode then
            hooks.start_combat_mode("evade_and_escape", combat_opts())
        end
        ui.refresh_hud()
        return true
    end

    function ui.trigger_passive_guard()
        if ui.pref_get("mod_profile") == "map_only" then return false end
        if hooks.toggle_passive_guard then
            hooks.toggle_passive_guard(combat_opts())
        end
        ui.refresh_hud()
        return true
    end

    function ui.trigger_stop()
        if hooks.stop_all_combat then hooks.stop_all_combat("stopped_by_hud") end
        ui.refresh_hud()
        return true
    end

    -- -----------------------------------------------------------------------
    -- Quick Settings & Click-to-Rebind Modal (`O` by default)
    -- -----------------------------------------------------------------------
    function ui.close_settings()
        if not st.modal then return end
        local m = st.modal
        st.modal = nil
        st.modal_toggle_at = rt_now()
        ui.unregister_ui_root(m)
        local fe = env.G and env.G.TheFrontEnd
        if fe and fe.PopScreen then env.pcall(fe.PopScreen, fe, m) end
    end

    function ui.on_disconnect()
        ui.close_settings()
        if st.pill and st.pill.root then ui.unregister_ui_root(st.pill.root) end
        st.pill = nil
        st.ring = nil
        st.hud = nil
        st.dragging = false
        st.last_theme_key = nil
    end

    function ui.open_settings()
        if st.modal then
            ui.close_settings()
            return
        end
        local fe = env.G and env.G.TheFrontEnd
        if not (fe and fe.PushScreen and env.require) then return end
        local ok_s, Screen = env.pcall(env.require, "widgets/screen")
        local ok_w, Widget = env.pcall(env.require, "widgets/widget")
        local ok_i, Image = env.pcall(env.require, "widgets/image")
        local ok_t, Text = env.pcall(env.require, "widgets/text")
        local ok_b, ImageButton = env.pcall(env.require, "widgets/imagebutton")
        if not (ok_s and ok_w and ok_i and ok_t) then return end

        st.modal_toggle_at = rt_now()
        local font = env.G.UIFONT or env.G.BODYTEXTFONT or "talkingfont"
        local modal = Screen("ConstantMindSettingsModal")
        local listening_slot = nil
        local status_msg = ""

        local backdrop = modal:AddChild(Image("images/global.xml", "square.tex"))
        backdrop:SetHAnchor(env.G.ANCHOR_MIDDLE or 0)
        backdrop:SetVAnchor(env.G.ANCHOR_MIDDLE or 0)
        backdrop:SetScaleMode(env.G.SCALEMODE_FILLSCREEN or 1)
        backdrop:SetTint(0, 0, 0, 0.55)

        local root = modal:AddChild(Widget("ConstantMindModalRoot"))
        root:SetHAnchor(env.G.ANCHOR_MIDDLE or 0)
        root:SetVAnchor(env.G.ANCHOR_MIDDLE or 0)
        root:SetScaleMode(env.G.SCALEMODE_PROPORTIONAL or 2)
        ui.register_ui_root(modal)

        local orig_modal_destroy = modal.OnDestroy
        modal.OnDestroy = function(self)
            if st.modal == self then
                st.modal = nil
                st.modal_toggle_at = rt_now()
            end
            ui.unregister_ui_root(self)
            if orig_modal_destroy then return orig_modal_destroy(self) end
        end

        local frame = root:AddChild(Image("images/global.xml", "square.tex"))
        frame:SetSize(720, 470)
        frame:SetTint(0.11, 0.09, 0.07, 0.96)
        local border = root:AddChild(Image("images/global.xml", "square.tex"))
        border:SetSize(728, 478)
        border:SetTint(0.68, 0.52, 0.24, 0.90)
        border:MoveToBack()

        local heading = root:AddChild(Text(font, 28, "Constant Mind — Quick Settings"))
        heading:SetPosition(0, 200, 0)
        heading:SetColour(0.96, 0.86, 0.56, 1)

        local subtitle = root:AddChild(Text(font, 16, "WASD / Click / Space / F / 1-0 always take instant manual control"))
        subtitle:SetPosition(0, 172, 0)
        subtitle:SetColour(0.78, 0.76, 0.70, 1)

        local feedback = root:AddChild(Text(font, 16, ""))
        feedback:SetPosition(0, -172, 0)
        feedback:SetColour(0.95, 0.76, 0.32, 1)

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
                set_btn_tint(btn, 0.22, 0.19, 0.15, 0.95)
                btn:SetText(text)
                btn:SetFont(font)
                btn:SetTextSize(20)
                btn:SetTextColour(0.96, 0.93, 0.86, 1)
                btn:SetOnClick(on_click)
            else
                btn = parent:AddChild(Widget("ModalBtn_" .. text))
                btn._on_click = on_click
            end
            btn:SetPosition(x, y, 0)
            return btn
        end

        local left_hdr = root:AddChild(Text(font, 20, "Map Oracle & Combat Options"))
        left_hdr:SetPosition(-175, 134, 0)
        left_hdr:SetColour(0.92, 0.84, 0.62, 1)

        local right_hdr = root:AddChild(Text(font, 20, "Keybinds (Click to Rebind)"))
        right_hdr:SetPosition(175, 134, 0)
        right_hdr:SetColour(0.92, 0.84, 0.62, 1)

        local toggle_rows = {}
        local toggle_specs = {
            {pref = "show_hud", label = "Compact HUD Pill"},
            {pref = "map_overlay_default", label = "MapScreen Heatmap"},
            {pref = "map_compass_arrow", label = "Frontier Compass Arrow"},
            {pref = "map_corner_minimap", label = "Corner HUD Minimap"},
            {pref = "map_heatmap_opacity", label = "Heatmap Opacity", kind = "opacity"},
            {pref = "combat_boss_auto_switch", label = "Auto-Switch Boss Specialist", combat = true},
            {pref = "combat_allow_heal", label = "Allow Combat Healing", combat = true},
            {pref = "combat_allow_craft", label = "Allow Emergency Crafting", combat = true},
            {pref = "combat_allow_panflute", label = "Allow Pan Flute", combat = true},
            {pref = "combat_world_ring", label = "Active Target Ring", combat = true},
        }

        local key_rows = {}

        local function refresh_modal()
            local map_only = ui.pref_get("mod_profile") == "map_only"
            for _, row in env.ipairs(toggle_rows) do
                local spec = row.spec
                if spec.kind == "opacity" then
                    local op = ui.pref_get(spec.pref) or 0.45
                    if row.btn.SetText then
                        row.btn:SetText(spec.label .. ": " .. env.tostring(env.math.floor(op * 100 + 0.5)) .. "%")
                    end
                else
                    local val = ui.pref_get(spec.pref) == true
                    local suffix = (spec.combat and map_only) and " [Map Only]" or (val and ": ON" or ": OFF")
                    if row.btn.SetText then row.btn:SetText(spec.label .. suffix) end
                    if spec.combat and map_only then
                        set_btn_tint(row.btn, 0.16, 0.16, 0.16, 0.70)
                    elseif val then
                        set_btn_tint(row.btn, 0.20, 0.42, 0.24, 0.95)
                    else
                        set_btn_tint(row.btn, 0.24, 0.18, 0.16, 0.95)
                    end
                end
            end
            for _, krow in env.ipairs(key_rows) do
                local is_cap = (listening_slot == krow.slot.pref)
                local ktxt = is_cap and "Press key..." or ui.get_key_label(ui.pref_get(krow.slot.pref))
                if krow.btn.SetText then krow.btn:SetText(krow.slot.label .. ": [" .. ktxt .. "]") end
                if is_cap then
                    set_btn_tint(krow.btn, 0.68, 0.48, 0.12, 0.98)
                else
                    set_btn_tint(krow.btn, 0.20, 0.18, 0.16, 0.95)
                end
            end
            feedback:SetString(status_msg)
        end

        for i, spec in env.ipairs(toggle_specs) do
            local y = 100 - (i - 1) * 26
            local btn = make_btn(root, spec.label, 300, 23, -175, y, function()
                if spec.combat and ui.pref_get("mod_profile") == "map_only" then
                    status_msg = "Disabled in Map Oracle Only profile"
                    refresh_modal()
                    return
                end
                if spec.kind == "opacity" then
                    local cur = ui.pref_get(spec.pref) or 0.45
                    local next_v = H.OPACITY_CHOICES[1]
                    for idx, ch in env.ipairs(H.OPACITY_CHOICES) do
                        if env.math.abs(cur - ch) < 0.05 then
                            next_v = H.OPACITY_CHOICES[(idx % #H.OPACITY_CHOICES) + 1]
                            break
                        end
                    end
                    ui.pref_set(spec.pref, next_v)
                else
                    ui.pref_set(spec.pref, not (ui.pref_get(spec.pref) == true))
                end
                status_msg = ""
                refresh_modal()
                ui.refresh_hud()
            end)
            toggle_rows[i] = {spec = spec, btn = btn}
        end

        for i, slot in env.ipairs(H.KEY_SLOTS) do
            local y = 96 - (i - 1) * 34
            local btn = make_btn(root, slot.label, 300, 28, 175, y, function()
                listening_slot = slot.pref
                status_msg = "Press any key for " .. slot.label .. " (Esc = Cancel, Del/Backspace = Unbind)"
                refresh_modal()
            end)
            key_rows[i] = {slot = slot, btn = btn}
        end

        -- Boss Specialist roster readout (extensible multi-boss registry).
        local boss_note = root:AddChild(Text(font, 15, "Boss Specialists Available: 1 (more coming soon)"))
        boss_note:SetPosition(175, -124, 0)
        boss_note:SetColour(0.86, 0.78, 0.56, 1)

        make_btn(root, "Reset to Defaults", 190, 32, -110, -206, function()
            listening_slot = nil
            ui.reset_defaults()
            status_msg = "Restored default settings & keybinds"
            refresh_modal()
        end)
        make_btn(root, "Close", 140, 32, 110, -206, function()
            ui.close_settings()
        end)

        -- Click-to-Rebind capture via Modal:OnRawKey(key, down) (#428 spec!).
        modal.OnRawKey = function(self, key, down)
            if not down then return true end
            if listening_slot then
                if key == (env.G.KEY_ESCAPE or 27) then
                    listening_slot = nil
                    status_msg = "Rebind cancelled"
                    refresh_modal()
                    return true
                end
                if key == (env.G.KEY_BACKSPACE or 8) or key == (env.G.KEY_DELETE or 127) then
                    ui.pref_set(listening_slot, false)
                    listening_slot = nil
                    status_msg = "Key unbound"
                    refresh_modal()
                    return true
                end
                if H.MODIFIER_KEYS[key] then
                    return true
                end
                if H.RESERVED_KEYS[key] then
                    status_msg = "Cannot bind reserved gameplay key (" .. ui.get_key_label(key) .. ")"
                    refresh_modal()
                    return true
                end
                -- Clear duplicate binding on any other Constant Mind slot.
                for _, sl in env.ipairs(H.KEY_SLOTS) do
                    if sl.pref ~= listening_slot and ui.pref_get(sl.pref) == key then
                        ui.pref_set(sl.pref, false)
                    end
                end
                ui.pref_set(listening_slot, key)
                status_msg = "Bound to [" .. ui.get_key_label(key) .. "]"
                listening_slot = nil
                refresh_modal()
                return true
            end
            if key == (env.G.KEY_ESCAPE or 27) then
                ui.close_settings()
                return true
            end
            if key == ui.pref_get("key_settings") then
                -- Same-frame debounce prevents unordered EventProcessor pairs() double-toggle!
                if (rt_now() - (st.modal_toggle_at or -100)) < 0.05 then return true end
                ui.close_settings()
                return true
            end
            return false
        end

        -- Test helper hooks so automated Lua sandbox tests can drive rebind directly.
        modal._cm_start_rebind = function(slot_pref) listening_slot = slot_pref; refresh_modal() end
        modal._cm_get_status = function() return status_msg end
        modal._cm_refresh = refresh_modal

        refresh_modal()
        st.modal = modal
        fe:PushScreen(modal)
    end

    -- -----------------------------------------------------------------------
    -- Compact Draggable Collapsible Top-Right HUD Pill + World Target Ring
    -- -----------------------------------------------------------------------
    function ui.attach_hud(hud)
        if not hud or not env.require then return end
        local ok_w, Widget = env.pcall(env.require, "widgets/widget")
        local ok_i, Image = env.pcall(env.require, "widgets/image")
        if not (ok_w and ok_i) then return end

        st.hud = hud
        -- World Target Ring lives on PlayerHud (unanchored raw pixels for TheSim:GetScreenPos).
        local ring = hud:AddChild(Widget("ConstantMindTargetRing"))
        ring:SetClickable(false)
        local r_top = ring:AddChild(Image("images/global.xml", "square.tex"))
        r_top:SetSize(36, 3); r_top:SetPosition(0, 18, 0); r_top:SetClickable(false)
        local r_bot = ring:AddChild(Image("images/global.xml", "square.tex"))
        r_bot:SetSize(36, 3); r_bot:SetPosition(0, -18, 0); r_bot:SetClickable(false)
        local r_left = ring:AddChild(Image("images/global.xml", "square.tex"))
        r_left:SetSize(3, 36); r_left:SetPosition(-18, 0, 0); r_left:SetClickable(false)
        local r_right = ring:AddChild(Image("images/global.xml", "square.tex"))
        r_right:SetSize(3, 36); r_right:SetPosition(18, 0, 0); r_right:SetClickable(false)
        ring:Hide()
        st.ring = {root = ring, bars = {r_top, r_bot, r_left, r_right}}

        if hud.controls then
            ui.attach_controls(hud.controls, hud)
        end
    end

    -- Attach compact top-right HUD pill once `PlayerHud:SetMainCharacter` creates `controls`!
    function ui.attach_controls(controls, hud)
        if not controls or not env.require then return end
        if st.pill and st.pill.controls == controls then return end
        local ok_w, Widget = env.pcall(env.require, "widgets/widget")
        local ok_i, Image = env.pcall(env.require, "widgets/image")
        local ok_t, Text = env.pcall(env.require, "widgets/text")
        local ok_b, ImageButton = env.pcall(env.require, "widgets/imagebutton")
        if not (ok_w and ok_i and ok_t) then return end

        if st.pill and st.pill.root then ui.unregister_ui_root(st.pill.root) end
        st.hud = hud or st.hud
        local font = env.G.UIFONT or env.G.BODYTEXTFONT or "talkingfont"
        local anchor = controls.topright_root or hud
        if not anchor then return end
        local pill = anchor:AddChild(Widget("ConstantMindHudPill"))
        pill:SetPosition(ui.pref_get("hud_pos_x") or -290, ui.pref_get("hud_pos_y") or -32, 0)
        ui.register_ui_root(pill)

        local header_bg = pill:AddChild(Image("images/global.xml", "square.tex"))
        header_bg:SetSize(224, 30)
        header_bg:SetTint(0.28, 0.33, 0.40, 0.94)

        local state_lbl = pill:AddChild(Text(font, 22, "OFF"))
        state_lbl:SetPosition(-24, 0, 0)
        state_lbl:SetColour(0.92, 0.94, 0.96, 1)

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
                set_btn_tint(btn, 0.16, 0.15, 0.14, 0.94)
                btn:SetText(text)
                btn:SetFont(font)
                btn:SetTextSize(18)
                btn:SetTextColour(0.94, 0.91, 0.84, 1)
                btn:SetOnClick(on_click)
            else
                btn = parent:AddChild(Widget("HudBtn_" .. text))
                btn._on_click = on_click
            end
            btn:SetPosition(x, y, 0)
            return btn
        end

        local cfg_btn = make_btn(pill, "Cfg", 32, 22, 68, 0, function() ui.open_settings() end)
        local col_btn = make_btn(pill, "-", 22, 22, 98, 0, function()
            ui.pref_set("hud_collapsed", not (ui.pref_get("hud_collapsed") == true))
            ui.refresh_hud()
        end)

        local actions_row = pill:AddChild(Widget("ConstantMindActionsRow"))
        local row_bg = actions_row:AddChild(Image("images/global.xml", "square.tex"))
        row_bg:SetSize(224, 28)
        row_bg:SetPosition(0, -30, 0)
        row_bg:SetTint(0.10, 0.09, 0.08, 0.90)

        local fight_btn = make_btn(actions_row, "Fight", 42, 22, -88, -30, function() ui.trigger_fight() end)
        local clear_btn = make_btn(actions_row, "Clear", 42, 22, -44, -30, function() ui.trigger_clear() end)
        local evade_btn = make_btn(actions_row, "Evade", 42, 22, 0, -30, function() ui.trigger_evade() end)
        local guard_btn = make_btn(actions_row, "Guard", 42, 22, 44, -30, function() ui.trigger_passive_guard() end)
        local stop_btn = make_btn(actions_row, "Stop", 42, 22, 88, -30, function() ui.trigger_stop() end)

        -- Right-click-drag on header bar: consume CONTROL_SECONDARY so world RMB never leaks!
        local orig_ctrl = pill.OnControl
        pill.OnControl = function(self, control, down)
            if self.focus and control == (env.G.CONTROL_SECONDARY or 1) then
                return true
            end
            if orig_ctrl then return orig_ctrl(self, control, down) end
            return false
        end
        local orig_mouse = pill.OnMouseButton
        pill.OnMouseButton = function(self, button, down, x, y)
            if button == (env.G.MOUSEBUTTON_RIGHT or 1001) then
                if down then
                    st.dragging = true
                    local inp = env.G and env.G.TheInput
                    local sp = inp and inp.GetScreenPosition and inp:GetScreenPosition() or nil
                    st.drag_origin_mx = (sp and sp.x) or x or 0
                    st.drag_origin_my = (sp and sp.y) or y or 0
                    local px, py = self:GetPosition():Get()
                    st.drag_origin_x, st.drag_origin_y = px or -290, py or -32
                    return true
                elseif st.dragging then
                    st.dragging = false
                    local px, py = self:GetPosition():Get()
                    ui.pref_set("hud_pos_x", env.math.floor((px or -290) + 0.5))
                    ui.pref_set("hud_pos_y", env.math.floor((py or -32) + 0.5))
                    return true
                end
            end
            if orig_mouse then return orig_mouse(self, button, down, x, y) end
            return false
        end

        st.pill = {
            root = pill,
            controls = controls,
            header_bg = header_bg,
            state_lbl = state_lbl,
            cfg_btn = cfg_btn,
            col_btn = col_btn,
            actions_row = actions_row,
            fight_btn = fight_btn,
            clear_btn = clear_btn,
            evade_btn = evade_btn,
            guard_btn = guard_btn,
            stop_btn = stop_btn,
        }
        st.last_theme_key = nil
        ui.refresh_hud()
    end

    function ui.refresh_hud()
        local p = st.pill
        if not p then return end
        if ui.pref_get("show_hud") == false then
            p.root:Hide()
            return
        end
        p.root:Show()
        local state_key = ui.current_state_key()
        local theme = H.STATE_THEMES[state_key] or H.STATE_THEMES.off
        if state_key ~= st.last_theme_key then
            p.header_bg:SetTint(theme.r, theme.g, theme.b, theme.a)
            p.state_lbl:SetString(theme.label)
            p.state_lbl:SetColour(theme.tr, theme.tg, theme.tb, 1)
            st.last_theme_key = state_key
        end
        local collapsed = ui.pref_get("hud_collapsed") == true or state_key == "map_only"
        if collapsed then
            p.actions_row:Hide()
        else
            p.actions_row:Show()
        end
        if p.col_btn and p.col_btn.SetText then
            p.col_btn:SetText(collapsed and "+" or "-")
        end
    end

    function ui.update_hud()
        if st.dragging and st.pill and env.G.TheInput then
            local inp = env.G.TheInput
            local rmb = env.G.MOUSEBUTTON_RIGHT or 1001
            if inp.IsMouseDown and not inp:IsMouseDown(rmb) then
                st.dragging = false
                local px, py = st.pill.root:GetPosition():Get()
                ui.pref_set("hud_pos_x", env.math.floor((px or -290) + 0.5))
                ui.pref_set("hud_pos_y", env.math.floor((py or -32) + 0.5))
            elseif inp.GetScreenPosition then
                local pos = inp:GetScreenPosition()
                if pos then
                    local ws = st.pill.root.GetWorldScale and st.pill.root:GetWorldScale() or nil
                    local sx = (ws and ws.x and ws.x > 0.1) and ws.x or 1.0
                    local sy = (ws and ws.y and ws.y > 0.1) and ws.y or 1.0
                    local nx = st.drag_origin_x + ((pos.x or 0) - st.drag_origin_mx) / sx
                    local ny = st.drag_origin_y + ((pos.y or 0) - st.drag_origin_my) / sy
                    st.pill.root:SetPosition(nx, ny, 0)
                end
            end
        end
        ui.refresh_hud()
        -- Update World Target Ring on active combat / miniboss target.
        local ring = st.ring
        if not ring then return end
        local show_ring = ui.pref_get("combat_world_ring") ~= false
            and ui.pref_get("mod_profile") ~= "map_only"
        local target_ent, is_boss = nil, false
        if show_ring and hooks.get_active_target_entity then
            target_ent, is_boss = hooks.get_active_target_entity()
        end
        local sim = env.G and env.G.TheSim
        if show_ring and target_ent and target_ent.IsValid and target_ent:IsValid()
            and target_ent.Transform and sim and sim.GetScreenPos then
            local tx, _, tz = target_ent.Transform:GetWorldPosition()
            local sx, sy = sim:GetScreenPos(tx, 0.8, tz)
            if sx and sy then
                ring.root:SetPosition(sx, sy, 0)
                local r, g, b = 0.88, 0.22, 0.20
                if is_boss then r, g, b = 0.95, 0.78, 0.20 end
                for _, bar in env.ipairs(ring.bars) do
                    bar:SetTint(r, g, b, 0.92)
                end
                ring.root:Show()
                return
            end
        end
        ring.root:Hide()
    end

    -- -----------------------------------------------------------------------
    -- Single TheInput:AddKeyHandler Dispatcher (Safe Input Guards #423/#428)
    -- -----------------------------------------------------------------------
    function ui.handle_key(key, down)
        if not down or key == nil then return false end
        local player = env.G and env.G.ThePlayer
        local hud = player and player.HUD
        local fe = env.G and env.G.TheFrontEnd
        if not (player and hud and fe) then return false end

        -- 1. MapScreen-scoped overlay toggle (`N` by default).
        local k_map = ui.pref_get("key_map_overlay")
        if k_map and key == k_map then
            local map_open = (hud.IsMapScreenOpen and hud:IsMapScreenOpen())
                or (fe.GetActiveScreen and fe:GetActiveScreen() and fe:GetActiveScreen().name == "MapScreen")
            if map_open and fe.textProcessorWidget == nil then
                if hooks.toggle_map_overlay then hooks.toggle_map_overlay() end
                return true
            end
            return false
        end

        -- 2. Gameplay HUD hotkeys: strict active HUD + no text focus + unpaused!
        if fe.GetActiveScreen and fe:GetActiveScreen() ~= hud then return false end
        if hud.HasInputFocus and hud:HasInputFocus() then return false end
        if fe.textProcessorWidget ~= nil then return false end
        if env.G.IsPaused and env.G.IsPaused() then return false end
        if env.G.TheNet and env.G.TheNet.IsServerPaused and env.G.TheNet:IsServerPaused() then return false end

        local k_cfg = ui.pref_get("key_settings")
        if k_cfg and key == k_cfg then
            -- Same-frame debounce prevents unordered EventProcessor pairs() double-toggle!
            if (rt_now() - (st.modal_toggle_at or -100)) < 0.05 then return true end
            ui.open_settings()
            return true
        end

        if player.HasTag and player:HasTag("playerghost") then return false end
        if ui.pref_get("mod_profile") == "map_only" then return false end

        local k_fight = ui.pref_get("key_fight")
        if k_fight and key == k_fight then return ui.trigger_fight() end
        local k_clear = ui.pref_get("key_clear")
        if k_clear and key == k_clear then return ui.trigger_clear() end
        local k_evade = ui.pref_get("key_evade")
        if k_evade and key == k_evade then return ui.trigger_evade() end
        local k_guard = ui.pref_get("key_passive_guard")
        if k_guard and key == k_guard then return ui.trigger_passive_guard() end
        return false
    end

    function ui.install_key_handler()
        if st.key_handler then return end
        local input = env.G and env.G.TheInput
        if input and input.AddKeyHandler then
            st.key_handler = input:AddKeyHandler(function(key, down)
                env.pcall(ui.handle_key, key, down)
            end)
        end
    end

    function ui.get_modal()
        return st.modal
    end

    return ui
end

-- Safe export for DST `CreateEnvironment` (`{GLOBAL=G}`), `strict.lua`, `modimport`, & Lua 5.3.
if _getfenv and _rawset and _pcall then
    local ok_e, cur_env = _pcall(function() return _getfenv(1) end)
    if ok_e and _type(cur_env) == "table" then _rawset(cur_env, "DST_MCP_UiCombatHud", M) end
else
    local ok_w = _pcall and _pcall(function() DST_MCP_UiCombatHud = M end)
    if not ok_w and _rawset and _type(_G0) == "table" then _rawset(_G0, "DST_MCP_UiCombatHud", M) end
end
return M
