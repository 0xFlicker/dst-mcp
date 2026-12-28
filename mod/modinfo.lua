local function L(tbl)
    if ChooseTranslationTable then
        return ChooseTranslationTable(tbl)
    end
    return tbl[1]
end

name = L({
    "Constant Mind — Neural Map & Combat",
    zh = "永恒心智 — 神经地图与战斗辅助",
    zhr = "永恒心智 — 神经地图与战斗辅助",
    zht = "永恆心智 — 神經地圖與戰鬥輔助",
})

description = L({
    "100% pure-Lua in-client neural Map Oracle (Surface & Caves fog prediction) and opt-in Combat & Miniboss AI.\n\n"
        .. "• Map Oracle: Fog probability heatmap, top POI pins, frontier compass arrow, and optional corner minimap.\n"
        .. "• Combat & Miniboss AI: Opt-in general combat, evade, passive guard, and automatic Boss Specialist switching.\n"
        .. "• Instant Manual Takeover: WASD, clicks, Space, F, or 1-0 immediately return full control to you.\n"
        .. "• Zero external setup, zero network calls, compatible with Lag Compensation OFF.\n\n"
        .. "Default keys (rebindable in-game via Quick Settings): O = Quick Settings, R = Fight / Miniboss, V = Clear Hostiles, X = Evade, K = Passive Guard, N = Map Overlay (on Map).\n"
        .. "Intended for solo, private, and friends-only worlds. Combat AI defaults to OFF.",
    zh = "100% 纯 Lua 客户端内置神经地图先知（地表与洞穴迷雾预测）与可选战斗/迷你首领辅助。\n\n"
        .. "• 地图先知：地图迷雾概率热力图、高概率目标标记、方向罗盘箭头与可选角落小地图。\n"
        .. "• 战斗与首领辅助：可选常规战斗、脱战闪避、被动警戒，以及受支持首领的自动专家切换。\n"
        .. "• 即时手动接管：任意 WASD、点击、空格、F 或 1-0 立即完全交还控制权。\n"
        .. "• 无需任何外部程序，零网络请求，完全兼容关闭延迟补偿。\n\n"
        .. "默认快捷键（游戏内按 O 打开快捷设置可直接点击改键）：O = 快捷设置，R = 战斗/首领，V = 清理敌对，X = 脱战闪避，K = 被动警戒，N = 地图覆盖层开关（地图界面内）。\n"
        .. "推荐用于单人、私人或好友联机世界；战斗辅助默认关闭。",
    zhr = "100% 纯 Lua 客户端内置神经地图先知（地表与洞穴迷雾预测）与可选战斗/迷你首领辅助。\n\n"
        .. "• 地图先知：地图迷雾概率热力图、高概率目标标记、方向罗盘箭头与可选角落小地图。\n"
        .. "• 战斗与首领辅助：可选常规战斗、脱战闪避、被动警戒，以及受支持首领的自动专家切换。\n"
        .. "• 即时手动接管：任意 WASD、点击、空格、F 或 1-0 立即完全交还控制权。\n"
        .. "• 无需任何外部程序，零网络请求，完全兼容关闭延迟补偿。\n\n"
        .. "默认快捷键（游戏内按 O 打开快捷设置可直接点击改键）：O = 快捷设置，R = 战斗/首领，V = 清理敌对，X = 脱战闪避，K = 被动警戒，N = 地图覆盖层开关（地图界面内）。\n"
        .. "推荐用于单人、私人或好友联机世界；战斗辅助默认关闭。",
    zht = "100% 純 Lua 客戶端內建神經地圖先知（地表與洞穴迷霧預測）與可選戰鬥/迷你首領輔助。\n\n"
        .. "• 地圖先知：地圖迷霧機率熱力圖、高機率目標標記、方向羅盤箭頭與可選角落小地圖。\n"
        .. "• 戰鬥與首領輔助：可選常規戰鬥、脫戰閃避、被動警戒，以及受支援首領的自動專家切換。\n"
        .. "• 即時手動接管：任意 WASD、點擊、空白鍵、F 或 1-0 立即完全交還控制權。\n"
        .. "• 無需任何外部程式，零網路請求，完全相容關閉延遲補償。\n\n"
        .. "預設快捷鍵（遊戲內按 O 開啟快捷設定即可直接點擊改鍵）：O = 快捷設定，R = 戰鬥/首領，V = 清理敵對，X = 脫戰閃避，K = 被動警戒，N = 地圖覆蓋層開關（地圖介面內）。\n"
        .. "推薦用於單人、私人或好友連線世界；戰鬥輔助預設關閉。",
})

author = "Constant Mind Contributors"
version = "0.24.2"
forumthread = ""

api_version = 10
dst_compatible = true
dont_starve_compatible = false
reign_of_giants_compatible = false
shipwrecked_compatible = false
hamlet_compatible = false
forge_compatible = false
gorge_compatible = false

client_only_mod = true
all_clients_require_mod = false
priority = -10

icon_atlas = "modicon.xml"
icon = "modicon.tex"

local function section_header(title)
    return {
        name = "",
        label = title,
        hover = "",
        options = {{description = "", data = 0}},
        default = 0,
    }
end

local unbound_label = L({
    "Disabled",
    zh = "未绑定",
    zhr = "未绑定",
    zht = "未綁定",
})

local key_options = {
    {description = unbound_label, data = false},
    {description = "A", data = 97},
    {description = "B", data = 98},
    {description = "C", data = 99},
    {description = "D", data = 100},
    {description = "E", data = 101},
    {description = "F", data = 102},
    {description = "G", data = 103},
    {description = "H", data = 104},
    {description = "I", data = 105},
    {description = "J", data = 106},
    {description = "K", data = 107},
    {description = "L", data = 108},
    {description = "M", data = 109},
    {description = "N", data = 110},
    {description = "O", data = 111},
    {description = "P", data = 112},
    {description = "Q", data = 113},
    {description = "R", data = 114},
    {description = "S", data = 115},
    {description = "T", data = 116},
    {description = "U", data = 117},
    {description = "V", data = 118},
    {description = "W", data = 119},
    {description = "X", data = 120},
    {description = "Y", data = 121},
    {description = "Z", data = 122},
    {description = "F1", data = 282},
    {description = "F2", data = 283},
    {description = "F3", data = 284},
    {description = "F4", data = 285},
    {description = "F5", data = 286},
    {description = "F6", data = 287},
    {description = "F7", data = 288},
    {description = "F8", data = 289},
    {description = "F9", data = 290},
    {description = "F10", data = 291},
    {description = "F11", data = 292},
}

local on_label = L({"On", zh = "开启", zhr = "开启", zht = "開啟"})
local off_label = L({"Off", zh = "关闭", zhr = "关闭", zht = "關閉"})

configuration_options = {
    section_header(L({"--- GENERAL ---", zh = "--- 常规设置 ---", zhr = "--- 常规设置 ---", zht = "--- 一般設定 ---"})),
    {
        name = "mod_profile",
        label = L({"Mod Profile", zh = "功能模式", zhr = "功能模式", zht = "功能模式"}),
        hover = L({
            "Choose Full (Map Oracle + opt-in Combat AI) or Map Oracle Only (disables all combat controls).",
            zh = "选择完整模式（地图先知 + 可选战斗辅助）或仅地图先知模式（完全禁用战斗控制）。",
            zhr = "选择完整模式（地图先知 + 可选战斗辅助）或仅地图先知模式（完全禁用战斗控制）。",
            zht = "選擇完整模式（地圖先知 + 可選戰鬥輔助）或僅地圖先知模式（完全停用戰鬥控制）。",
        }),
        options = {
            {description = L({"Full (Map + Combat)", zh = "完整模式（地图+战斗）", zhr = "完整模式（地图+战斗）", zht = "完整模式（地圖+戰鬥）"}), data = "full"},
            {description = L({"Map Oracle Only", zh = "仅地图先知", zhr = "仅地图先知", zht = "僅地圖先知"}), data = "map_only"},
        },
        default = "full",
    },
    {
        name = "show_hud",
        label = L({"Show Compact HUD Pill", zh = "显示右上角状态条", zhr = "显示右上角状态条", zht = "顯示右上角狀態列"}),
        hover = L({
            "Show the draggable, collapsible status and action bar in the top-right corner.",
            zh = "在屏幕右上角显示可拖拽、可折叠的状态与快捷操作条。",
            zhr = "在屏幕右上角显示可拖拽、可折叠的状态与快捷操作条。",
            zht = "在螢幕右上角顯示可拖曳、可折疊的狀態與快捷操作列。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },

    section_header(L({"--- MAP ORACLE ---", zh = "--- 地图先知 ---", zhr = "--- 地图先知 ---", zht = "--- 地圖先知 ---"})),
    {
        name = "map_overlay_default",
        label = L({"MapScreen Heatmap & Pins", zh = "地图热力图与目标标记", zhr = "地图热力图与目标标记", zht = "地圖熱力圖與目標標記"}),
        hover = L({
            "Show neural fog heatmap, top POI pins, and frontier drawer when opening the map.",
            zh = "打开地图时显示神经迷雾热力图、高概率目标标记与侧边选择器。",
            zhr = "打开地图时显示神经迷雾热力图、高概率目标标记与侧边选择器。",
            zht = "開啟地圖時顯示神經迷霧熱力圖、高機率目標標記與側邊選擇器。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },
    {
        name = "map_compass_arrow",
        label = L({"Frontier Compass Arrow", zh = "探索方向罗盘箭头", zhr = "探索方向罗盘箭头", zht = "探索方向羅盤箭頭"}),
        hover = L({
            "Show a screen-edge arrow pointing toward the highest-value frontier for your selected target.",
            zh = "在屏幕边缘显示指向当前所选目标最佳探索方向的箭头。",
            zhr = "在屏幕边缘显示指向当前所选目标最佳探索方向的箭头。",
            zht = "在螢幕邊緣顯示指向目前所選目標最佳探索方向的箭頭。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },
    {
        name = "map_corner_minimap",
        label = L({"Corner HUD Minimap", zh = "角落常驻小地图（可选）", zhr = "角落常驻小地图（可选）", zht = "角落常駐小地圖（可選）"}),
        hover = L({
            "Optional corner minimap with oracle indicator. Automatically yields to Minimap HUD if installed.",
            zh = "可选的右上角小地图与先知方向标；如已安装 Minimap HUD 会自动让位。",
            zhr = "可选的右上角小地图与先知方向标；如已安装 Minimap HUD 会自动让位。",
            zht = "可選的右上角小地圖與先知方向標；如已安裝 Minimap HUD 會自動讓位。",
        }),
        options = {
            {description = off_label, data = false},
            {description = on_label, data = true},
        },
        default = false,
    },
    {
        name = "map_heatmap_opacity",
        label = L({"Heatmap Opacity", zh = "热力图透明度", zhr = "热力图透明度", zht = "熱力圖透明度"}),
        hover = L({
            "Peak opacity of the fog probability heatmap on the map screen.",
            zh = "地图迷雾概率热力图的最高不透明度。",
            zhr = "地图迷雾概率热力图的最高不透明度。",
            zht = "地圖迷霧機率熱力圖的最高不透明度。",
        }),
        options = {
            {description = "25%", data = 0.25},
            {description = "45%", data = 0.45},
            {description = "60%", data = 0.60},
            {description = "75%", data = 0.75},
        },
        default = 0.45,
    },

    section_header(L({"--- COMBAT & MINIBOSS AI ---", zh = "--- 战斗与首领辅助 ---", zhr = "--- 战斗与首领辅助 ---", zht = "--- 戰鬥與首領輔助 ---"})),
    {
        name = "combat_passive_guard_default",
        label = L({"Passive Guard on Join", zh = "进入世界默认开启被动警戒", zhr = "进入世界默认开启被动警戒", zht = "進入世界預設開啟被動警戒"}),
        hover = L({
            "Automatically defend if an enemy ambushes you while idle. Off by default.",
            zh = "闲置时遭敌对生物偷袭自动触发防御；默认关闭。",
            zhr = "闲置时遭敌对生物偷袭自动触发防御；默认关闭。",
            zht = "閒置時遭敵對生物偷襲自動觸發防禦；預設關閉。",
        }),
        options = {
            {description = off_label, data = false},
            {description = on_label, data = true},
        },
        default = false,
    },
    {
        name = "combat_boss_auto_switch",
        label = L({"Auto-Switch Boss Specialist", zh = "自动切换首领专家模型", zhr = "自动切换首领专家模型", zht = "自動切換首領專家模型"}),
        hover = L({
            "Automatically route supported minibosses to their dedicated Boss Specialist model when fighting.",
            zh = "在面对受支持的迷你首领时自动切换至对应的首领专家策略。",
            zhr = "在面对受支持的迷你首领时自动切换至对应的首领专家策略。",
            zht = "在面對受支援的迷你首領時自動切換至對應的首領專家策略。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },
    {
        name = "combat_allow_heal",
        label = L({"Allow Combat Healing", zh = "允许战斗中自动回血", zhr = "允许战斗中自动回血", zht = "允許戰鬥中自動回血"}),
        hover = L({
            "Allow eating carried healing foods during active neural combat.",
            zh = "允许在神经战斗中食用背包内的回血食物。",
            zhr = "允许在神经战斗中食用背包内的回血食物。",
            zht = "允許在神經戰鬥中食用背包內的回血食物。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },
    {
        name = "combat_allow_craft",
        label = L({"Allow Emergency Crafting", zh = "允许战斗中应急制作", zhr = "允许战斗中应急制作", zht = "允許戰鬥中應急製作"}),
        hover = L({
            "Allow crafting replacement torch, weapon, or armor during active combat if ingredients are carried.",
            zh = "允许在携带足够材料时于战斗中应急制作火把、武器或护甲。",
            zhr = "允许在携带足够材料时于战斗中应急制作火把、武器或护甲。",
            zht = "允許在攜帶足夠材料時於戰鬥中應急製作火把、武器或護甲。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },
    {
        name = "combat_allow_panflute",
        label = L({"Allow Pan Flute", zh = "允许使用排箫控场", zhr = "允许使用排箫控场", zht = "允許使用排簫控場"}),
        hover = L({
            "Allow playing a carried Pan Flute in overwhelming group encounters.",
            zh = "允许在危急群战中使用背包内的排箫控场。",
            zhr = "允许在危急群战中使用背包内的排箫控场。",
            zht = "允許在危急群戰中使用背包內的排簫控場。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },
    {
        name = "combat_world_ring",
        label = L({"Show Active Target Ring", zh = "显示当前战斗目标指示圈", zhr = "显示当前战斗目标指示圈", zht = "顯示目前戰鬥目標指示圈"}),
        hover = L({
            "Display a clean color-coded target indicator on the active combat or miniboss target.",
            zh = "在当前锁定的战斗或首领目标上显示清晰的纯色指示圈。",
            zhr = "在当前锁定的战斗或首领目标上显示清晰的纯色指示圈。",
            zht = "在目前鎖定的戰鬥或首領目標上顯示清晰的純色指示圈。",
        }),
        options = {
            {description = on_label, data = true},
            {description = off_label, data = false},
        },
        default = true,
    },

    section_header(L({"--- KEYBINDS (Rebindable In-Game) ---", zh = "--- 快捷键（游戏内可改键） ---", zhr = "--- 快捷键（游戏内可改键） ---", zht = "--- 快捷鍵（遊戲內可改鍵） ---"})),
    {
        name = "key_settings",
        label = L({"Quick Settings & Keybinds", zh = "快捷设置与改键面板", zhr = "快捷设置与改键面板", zht = "快捷設定與改鍵面板"}),
        hover = L({
            "Open the in-game Quick Settings & Click-to-Rebind modal.",
            zh = "打开游戏内快捷设置与点击改键窗口。",
            zhr = "打开游戏内快捷设置与点击改键窗口。",
            zht = "開啟遊戲內快捷設定與點擊改鍵視窗。",
        }),
        options = key_options,
        default = 111, -- KEY_O
    },
    {
        name = "key_fight",
        label = L({"Fight / Miniboss", zh = "战斗 / 迷你首领", zhr = "战斗 / 迷你首领", zht = "戰鬥 / 迷你首領"}),
        hover = L({
            "Engage the hovered target or nearest hostile (auto-switches to Boss Specialist for supported minibosses). Press again to stop.",
            zh = "攻击鼠标指向目标或最近敌人（受支持首领自动切换专家策略），再次按下停止。",
            zhr = "攻击鼠标指向目标或最近敌人（受支持首领自动切换专家策略），再次按下停止。",
            zht = "攻擊滑鼠指向目標或最近敵人（受支援首領自動切換專家策略），再次按下停止。",
        }),
        options = key_options,
        default = 114, -- KEY_R
    },
    {
        name = "key_clear",
        label = L({"Clear Hostiles", zh = "清理周围敌对", zhr = "清理周围敌对", zht = "清理周圍敵對"}),
        hover = L({
            "Clear nearby hostile mobs until safe. Press again to stop.",
            zh = "持续清理周围敌对生物直至安全，再次按下停止。",
            zhr = "持续清理周围敌对生物直至安全，再次按下停止。",
            zht = "持續清理周圍敵對生物直至安全，再次按下停止。",
        }),
        options = key_options,
        default = 118, -- KEY_V
    },
    {
        name = "key_evade",
        label = L({"Evade & Escape", zh = "脱战闪避", zhr = "脱战闪避", zht = "脫戰閃避"}),
        hover = L({
            "Disengage and evade nearby pursuers safely. Press again to stop.",
            zh = "脱离战斗并安全闪避追击者，再次按下停止。",
            zhr = "脱离战斗并安全闪避追击者，再次按下停止。",
            zht = "脫離戰鬥並安全閃避追擊者，再次按下停止。",
        }),
        options = key_options,
        default = 120, -- KEY_X
    },
    {
        name = "key_passive_guard",
        label = L({"Toggle Passive Guard", zh = "切换被动警戒", zhr = "切换被动警戒", zht = "切換被動警戒"}),
        hover = L({
            "Toggle automatic ambush defense while idle.",
            zh = "开启或关闭闲置遇袭时的自动防御。",
            zhr = "开启或关闭闲置遇袭时的自动防御。",
            zht = "開啟或關閉閒置遇襲時的自動防禦。",
        }),
        options = key_options,
        default = 107, -- KEY_K
    },
    {
        name = "key_map_overlay",
        label = L({"MapScreen Overlay Toggle", zh = "地图覆盖层开关（地图内）", zhr = "地图覆盖层开关（地图内）", zht = "地圖覆蓋層開關（地圖內）"}),
        hover = L({
            "Toggle the Map Oracle heatmap & drawer while viewing the map.",
            zh = "在地图界面内显示或隐藏神经热力图与目标选择抽屉。",
            zhr = "在地图界面内显示或隐藏神经热力图与目标选择抽屉。",
            zht = "在地圖介面內顯示或隱藏神經熱力圖與目標選擇抽屜。",
        }),
        options = key_options,
        default = 110, -- KEY_N
    },
}
