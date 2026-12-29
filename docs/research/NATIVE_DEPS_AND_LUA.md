# Native Dependency Inventory & DST-Lua Compatibility Analysis

**Scope:** `RUNTIME_PLAN.md` Sections 1 & 2 — installed build verification, complete DST Lua dialect & compiler audit, authoritative Mach-O C++ binding inventory, Root A (dedicated-server startup) vs Root B (incremental minimal gameplay path through Overworld, Caves/AG, and `dst-mcp` MapUNet client runtime), host-to-Lua callbacks, and hot-path prioritization for `dst-lua`.

**Evidence key:**
- **[Mach-O]** — Read-only static inspection & disassembly of the installed macOS x86_64 dedicated server binary (`<DST_APP>/Contents/MacOS/dontstarve_dedicated_server_nullrenderer`).
- **[AST / Archive]** — In-memory full-archive lexical/AST/scope scan of all 4,133 entries (4,119 Lua entries) in `scripts.zip`.
- **[Sibling Read-Only]** — Read-only inspection of sibling `dst-mcp/mod/modmain.lua` and `dst-mcp/mod/scripts/dst_mcp/*.lua` runtime contracts.
- **[Bench `#13` / Cross-Ref `#10`,`#11`,`#14`]** — Cross-referenced Wave 1 swarm measurements (`@rust-architect`, `@anim-researcher`, `@world-save-researcher`, `@physics-researcher`).
- **[Live `#17`]** — Authoritative live headless macOS DST server measurements on build `768999` (`@live-tester`, `docs/research/LIVE_DST_MEASUREMENTS.md`), closing all `#12` builtin/clock/limit verifications.

All private probe scripts and raw JSON dumps are kept strictly under `.local/probes/lua_deps/` (gitignored). No Klei source, extracted scripts, binaries, or private host paths are included in this document.

---

## Executive Summary

1. **Exact Build Provenance (`768999`) [Mach-O / Archive]:** The installed macOS Steam DST dedicated server and data bundle are **DST build `768999`** (network protocol `731`, release branch, `x86_64` Mach-O, Steam `appmanifest_322330` `buildid = 27588026`). Every single one of the **4,133** archive entries in the Steam bundle's `data/databundles/scripts.zip` matches the sibling workspace copy (`dst-mcp/.local/scripts.zip`) with **0 missing files, 0 size differences, and 0 CRC-32 differences** (only outer ZIP container metadata differs).
2. **Exact Klei Lua 5.1.4 Compiler Customization [Mach-O]:** Disassembling `indexupvalue` and `new_localvar` in the macOS server binary proves that Klei compiles standard PUC-Rio **Lua 5.1.4** with a **single compiler-limit change**: **`LUAI_MAXUPVALUES = 160` (`0xA0`)** instead of upstream's `60` (`0x3C`). All other limits (`LUAI_MAXVARS = 200`, `MAXSTACK = 250`, `LUAI_MAXCCALLS = 200`, `MAXARG_Bx = 262143`) remain standard Lua 5.1.4.
3. **100% Gameplay Script Parse Coverage [AST / Archive]:** A full Lua 5.1 recursive-descent scope analyzer parsed all **4,118** source `.lua` files (`51.59 MB` uncompressed) with **0 syntax errors**:
   - **Exactly 1 function** in the entire game exceeds 60 upvalues: `scripts/components/weather.lua:879` (`self:OnUpdate`, **73 upvalues**; #2 is `scripts/prefabs/player_common.lua:1968` at **57**, #3 is `scripts/prefabs/beefalo.lua:1065` at **56**). `caveweather.lua` peaks at 43 upvalues.
   - Max active locals is **188** (`scripts/prefabs/hats.lua:16`), safely below `200`. Max syntax nesting depth is **31**.
   - **0** identifiers named `goto` exist anywhere in the archive (zero keyword conflict with LuaJIT 2.1).
   - **1** file contains a non-UTF-8 byte (`scripts/easing.lua`, Latin-1 `0xA9` copyright byte at offset 295) — the Rust loader **must** pass raw `&[u8]` to Lua without UTF-8 decoding.
   - **1** file is precompiled bytecode: `scripts/nis/xbnyn.lua` (Lua 5.1, little-endian, **32-bit `sizeof(size_t) = 4`**). Its only dynamic loader (`PlayNIS`) has **0 callers** anywhere in `scripts.zip`; it is unreachable legacy content.
   - **Runtime Verdict:** Both patched **LuaJIT 2.1** (`LJ_MAX_UPVAL = 120`, `LUAJIT_ENABLE_LUA52COMPAT` **OFF**, plus stdlib shims `string.gfind = string.gmatch`, `math.mod = math.fmod`, and a **custom unsigned-32-bit `bit` table** — NOT raw LuaJIT signed `bit`!) and patched **PUC Lua 5.1.4/5.1.5** (`LUAI_MAXUPVALUES = 160`) load **4,118 / 4,118** source scripts cleanly (confirmed empirically by `@rust-architect` `#13`). LuaJIT 2.1 delivers **7.6× higher throughput** than PUC Lua 5.1.5 (`6.12 ms` vs `46.8 ms` for 1,000 Hunger entities × 900 ticks, `4,905×` real-time) with lower Lua heap (`2.92 MiB` vs `3.93 MiB`), making **patched LuaJIT 2.1** the clear primary VM for `dst-lua` (with optional PUC Lua 5.1.5 feature parity check). **Two critical live-verified traps `[Live #17]`:** (a) `TheSim:GetTickTime()` **must** return `f32(1.0 / 30.0) as f64` (`0.033333335071802139`), NOT `f64(1.0 / 30.0)`, or every `FrameEvent(k)` shifts `+1` tick late; (b) `_G.bit` **must** return **unsigned 32-bit** values (`0..4294967295`, e.g., `bit.bnot(0) == 4294967295`), NOT LuaJIT's signed 32-bit `require("bit")` (`-1`)!
4. **Critical `mlua` Binding Requirement — Mutable `Lunar<T>` Class Tables [Mach-O / AST]:** Klei registers all **70** C++ native classes (**1,512** total methods) via the C++ **`Lunar<T>`** template binder. `Lunar<T>` exposes each class's method table as a **mutable Lua global table `_G.<ClassName>`** and sets every userdata instance's metatable `__index = _G.<ClassName>`. Scripts rely on this **at load time**:
   - `scripts/entityscript.lua:172` captures `Entity.AddNetwork` and replaces `Entity:AddNetwork()` on `_G.Entity`.
   - `scripts/components/map.lua:3` captures `Map.SetTile`, wraps `Map:SetTile()`, and injects **110 Lua methods** (including `Map:IsPassableAtPoint`, `Map:IsAboveGroundAtPoint`, `Map:CanDeployAtPoint`) directly onto `_G.Map`!
   - Standard opaque `mlua::UserDataMethods` blocks both. `dst-lua` **must** replicate `Lunar<T>`'s mutable global class-table dispatch pattern.
5. **Root A vs Root B Surface Comparison [AST / Archive]:** Normal dedicated-server startup (`main.lua`) eagerly imports **259–563 modules** and executes **7,622** top-level native calls (~7,100+ of which are cosmetic skin/scrapbook/cookbook `TheInventory:Add*` registrations). In contrast, the incremental gameplay path starts at **12 modules** (`Entity` + `Hunger`: 21 `entity` + 14 `TheSim` + 5 `Transform` methods) and scales cleanly to **703 modules** for full Overworld + Caves/Ancient Guardian (`B5`), requiring only **~20 core Tier-1 native classes** (~290 distinct gameplay methods out of 1,512 in the binary).

---

## 1. Installed Build Verification & Archive Census

### 1.1 Build Identity & `scripts.zip` Equivalence

| Property | macOS Steam DST Install | Sibling Workspace (`dst-mcp/.local/scripts.zip`) | Verification Basis |
| --- | --- | --- | --- |
| DST Revision / Build | **`768999`** (network protocol **`731`**, `release`, `x64`) | **`768999`** (100% matching file contents) | `[Mach-O]` `hashes.txt` (`revision 0000373638393939`) & binary cstrings |
| Steam App / Build ID | App `322330`, `buildid = 27588026` | N/A | `[Mach-O]` `appmanifest_322330.acf` |
| Server Executable | `dontstarve_dedicated_server_nullrenderer` (`Mach-O 64-bit x86_64`, `6,737,968` bytes, stripped, runs via Rosetta 2 on ARM64) | N/A | `[Mach-O]` `file`, `nm`, `otool -L` |
| `scripts.zip` Container Size | `57,967,512` bytes | `57,967,512` bytes | `[Archive]` exact byte-size match |
| `scripts.zip` Outer SHA-256 | `3892a9c1...4f7db7828` | `fd918a5b...1313318125` | Outer ZIP metadata differs (e.g., packaging attrs/timestamps) |
| Archive Entry Comparison | `4,133` entries | `4,133` entries (`0` added, `0` removed, `0` size/CRC diffs) | `[Archive]` every entry's `(file_size, CRC)` is **100% identical** |

### 1.2 Archive Composition (`4,133` Entries)

| Category | Count | Uncompressed Size | Notes |
| --- | ---: | ---: | --- |
| Lua source files (`.lua`, text) | 4,118 | `51,574,674` bytes (~49.19 MiB) | `0` UTF-8 BOMs; `1` non-UTF-8 Latin-1 comment (`scripts/easing.lua`); `0` Lua 5.1 syntax errors |
| Lua precompiled bytecode (`.lua`) | 1 | `18,900` bytes | `scripts/nis/xbnyn.lua` (32-bit Lua 5.1 bytecode, unreachable) |
| Non-Lua data entries | 14 | `~236 MiB` | 12 `.po` localization catalogs (`15–20 MB` each), `strings.pot`, `controller.vdf` |
| **Total** | **4,133** | — | Includes 1,637 prefabs, 836 components, 265 stategraphs, 200 brains |

---

## 2. DST-Specific Lua Dialect, Compiler Limits & Runtime Selection

### 2.1 Exact Compiled Lua 5.1.4 Limits [Mach-O Disassembly]

The dedicated server statically links PUC-Rio **Lua 5.1.4** (`$Lua: Lua 5.1.4 Copyright (C) 1994-2008 Lua.org, PUC-Rio $`). Locating RIP-relative xrefs in `__TEXT,__text` to Lua's compiler error strings in `__TEXT,__cstring` recovers Klei's exact compiled constants:

| Lua 5.1.4 Macro | Upstream Default | Klei Build `768999` | Mach-O Evidence (`__TEXT,__text`) | Archive Observed Max |
| --- | ---: | ---: | --- | ---: |
| **`LUAI_MAXUPVALUES`** | `60` (`0x3C`) | **`160` (`0xA0`)** | `indexupvalue` checks `cmpb $-0x61, %al` (`nups <= 159`), passes `$0xa0` to `errorlimit("upvalues")`; **confirmed live `[Live #17]`** (160 passes, 161 fails) | **73** (`components/weather.lua:879`) |
| `LUAI_MAXVARS` | `200` (`0xC8`) | `200` (`0xC8`) | `new_localvar` checks `cmpl $0xc8, %eax`, passes `$0xc8` to `errorlimit("local variables")`; **confirmed live `[Live #17]`** (200 passes, 201 fails) | **188** (`prefabs/hats.lua:16`) |
| `MAXSTACK` | `250` (`0xFA`) | `250` (`0xFA`) | `luaK_checkstack` checks `cmpl $0xfa, %ebx` -> `"function or expression too complex"` | `< 250` (all 4,118 compile) |
| `LUAI_MAXCCALLS` | `200` (`0xC8`) | `200` (`0xC8`) | `enterlevel` checks `cmpl $0xc9, %eax` (`> 200` syntax levels); assignment limit `200 - nCcalls` | **31** (`serverlistingscreen.lua`) |
| `MAXARG_Bx` (constants) | `262,143` (`0x3FFFF`) | `262,143` (`0x3FFFF`) | `addk` / `addprototype` passes `$0x3ffff` -> `"constant table overflow"` | `< 262,143` |
| `MAX_INT - 2` (table ctor) | `2^31 - 3` | `0x7FFFFFFD` | Constructor item check `cmpl $0x7ffffffe` | Well under limit |

### 2.2 Archive-Wide Compiler Headroom & Outliers [AST / Archive]

All 4,118 text Lua files were parsed with a full Lua 5.1 lexical-scope analyzer tracking Lua's exact upvalue hoisting rules (including intermediate enclosing functions and hidden `for`-loop locals):

| Metric | #1 (Highest) | #2 | #3 | #4 | #5 |
| --- | --- | --- | --- | --- | --- |
| **Upvalues per function** | **`components/weather.lua:879` `self:OnUpdate` (`73`)** | `prefabs/player_common.lua:1968` `MakePlayerCharacter` (`57`) | `prefabs/beefalo.lua:1065` `beefalo` (`56`) | `prefabs/corpses.lua:617` `fn` (`55`) | `prefabs/warg.lua:812` & `crabking.lua:1580` (`54`) |
| **Active locals per function** | `prefabs/hats.lua:16` `MakeHat` (`188`) | `wx78_moduledefs.lua:1` `<chunk>` (`162`) | `prefabs/stalker.lua:1` (`137`) | `components/weather.lua:5` (`137`) | `prefabs/merm.lua:1` & `hermitcrab.lua:1` (`121`) |

- **`components/weather.lua:879` is the SOLE function in the entire 4,119-file archive exceeding 60 upvalues.** It is reachable on every Overworld (`prefabs/forest_network.lua` -> `inst:AddComponent("weather")`). Raising the compiler upvalue limit to `>= 73` (`120` in LuaJIT 2.1, `160` in Lua 5.1.4) cleanly resolves it with **zero modifications to Klei scripts**.
- **`components/caveweather.lua`** (Caves shard weather) peaks at **43 upvalues** (`self:OnUpdate` line 597) and **95 locals** — no limit breach.
- **`scripts/easing.lua` non-UTF-8 byte:** Contains raw byte `0xA9` (Latin-1 `©`) at byte offset `295` inside a comment. Passing `&[u8]` directly to `lua_load` / `mlua::Lua::load(bytes)` handles it identically to DST; decoding as Rust `&str` fails.
- **`scripts/nis/xbnyn.lua` bytecode analysis:** 12-byte header is `1b 4c 75 61 51 00 01 04 04 04 08 00` — Lua **5.1** (`0x51`), format `0`, little-endian, `sizeof(int)=4`, **`sizeof(size_t)=4` (32-bit)**, `sizeof(Instruction)=4`, `sizeof(lua_Number)=8` (IEEE 754 `f64`), non-integral. Even 64-bit PUC Lua 5.1.4 rejects `sizeof(size_t)=4` bytecode. Searching all 4,118 source files confirms **0 references** to `xbnyn` and **0 callers** of `PlayNIS` (`mainfunctions.lua:869`). It is dead legacy single-player content and safely excluded.

### 2.3 Standard Libraries, Sandboxing & Lua 5.1 Compatibility Surface

Mach-O `luaL_Reg` extraction (`__DATA,__const`) and full-archive scans establish Klei's exact stdlib configuration:

| Stdlib / Feature | Klei Server Binary `[Mach-O]` | Archive Usage `[AST]` | LuaJIT 2.1 Default | Action Required for `dst-lua` |
| --- | --- | --- | --- | --- |
| `luaL_openlibs` list | `package`, `table`, `string`, `math`, `debug`, `os` (`io` omitted from `lualibs[]`, opened separately on dedicated server `[Live #17]`: `type(io) == "table"`) | `io` unused in gameplay (`dofile`/`loadfile` available) | Opens `io` too | Keep `debug` open (required by `strict.lua`!); sandbox `io` as needed |
| `os` library | Restricted to **4 functions**: `clock`, `date`, `difftime`, `time` (no `execute`/`exit`/`getenv`/`remove`/`rename`/`tmpname`) | `os.time()` (`main.lua:6`), `os.date`, `os.difftime`; `profiler.lua:3` overwrites `os.clock = walltime` | Full `os` | Expose `clock`/`date`/`difftime`/`time` (deterministic overrides for sim time/seed) |
| `strict.lua` (`_G` MT) | Calls `debug.getinfo(2, "S").what` on every global read/write | Loaded at `main.lua:178` | Supported | Host must set globals from Rust/C (`what == "C"`) or pre-declare via `global(...)` |
| `LUA_COMPAT_VARARG` (implicit `arg`) | Enabled | **3 functions**: `mods.lua:154` (active mod wrapper!), `consolecommands.lua:1204`, `debugcommands.lua:1929` | Enabled **only when `LUAJIT_ENABLE_LUA52COMPAT` is OFF** | **Keep `LUAJIT_ENABLE_LUA52COMPAT` OFF!** |
| `LUA_COMPAT_GFIND` (`string.gfind`) | Present in `string` table | **1 hit**: `scripts/util.lua:1337` | **Missing in LuaJIT 2.1** | Shim **`string.gfind = string.gmatch`** at VM boot |
| `LUA_COMPAT_GETN` (`table.getn`/`setn`/`foreach`/`foreachi`/`maxn`) | All 5 present in `table` table | `table.getn` (`16` hits), `table.foreach`/`foreachi` (`0`), `table.maxn` (`0`), `table.setn` (`0`) | Present in LuaJIT 2.1 (5.1 mode) | Verify `table.getn` exists; add shim if stripped |
| `math.pow` / `math.mod` | `math.pow` present (`28` math fns; `math.mod` absent) | `math.pow` (`24` active hits), `math.mod` (`0` hits) | `math.pow` present; `math.mod` absent | Add defensive `math.mod = math.fmod` |
| `unpack`, `loadstring`, `setfenv`, `getfenv`, `module`, `newproxy`, `gcinfo` | All present in base table (`24` base fns) | `unpack` (`562`), `loadstring` (`14`), `setfenv` (`7`), `getfenv` (`4`), `newproxy` (`4`), `module` (`3`), `gcinfo` (`0`) | All present in LuaJIT 2.1 (5.1 mode) | Native support — zero shims needed |
| `goto` keyword | Not a keyword in Lua 5.1.4 | **0 identifiers** named `goto` in all 4,118 files | Keyword in LuaJIT 2.1 | Zero conflict |
| `json` library | Pure Lua `scripts/json.lua` (`523` lines); C++ uses internal JSON parser | `100` `json.*` calls + `32` in `dst-mcp` | Pure Lua loads cleanly | Loaded from `scripts.zip` (`require("json")`) |
| `math.random` / `randomseed` | libc PRNG (platform-dependent); seeded at `main.lua:6` | Ubiquitous in combat, loot, weather, brains | Deterministic Tausworthe PRNG | **Override with `dst-core` deterministic seeded PRNG** for bit-exact cross-platform replay |

### 2.4 Klei Custom Native Global C Functions & Boot Constants

Recovered directly from the server binary's contiguous initialization string table (`[Mach-O]`) and cross-referenced against all 4,118 scripts (`[AST]`):

#### Boot Constants (set on `_G` before `scripts/main.lua`)
| Constant | Recommended Headless Authoritative Sim Value | Notes |
| --- | --- | --- |
| `PLATFORM` | `"LINUX_STEAM"` or `"OSX_STEAM"` | Used in 140 guards (`IsNotConsole()`, `IsSteam()`, `IsLinux()`). Avoid `"WIN32_RAIL"` / `"PS4"`. |
| `DIST_PLATFORM` | `"STEAM"` | Distribution platform tag |
| `CONFIGURATION` | `"PRODUCTION"` | Setting `"PRODUCTION"` disables debugger (`main.lua:88`) and `CHEATS_ENABLED` (`main.lua:63`) |
| `BRANCH` | `"release"` | Sets `ENCODE_SAVES = true`, disables `DEBUG_MENU_ENABLED` (`main.lua:69`) |
| `APP_VERSION` | `"768999"` | Exact DST build string |
| `APP_ARCHITECTURE` / `APP_OS_ARCHITECTURE` | `"x64"` / `"arm64"` | Informational |
| `APP_BUILD_DATE` / `APP_BUILD_TIME` | `"2026-01-01"` / `"00:00:00"` | Informational |
| `MODS_ENABLED` | `false` (or `true` when hosting `dst-mcp`) | Controls mod loading in `main.lua` |
| `MODS_ROOT` | `""` | Mod root path |
| `CONSOLE_ENABLED` | `true` | Console command availability |
| `APP_REGION` | `""` | Region string |
| `IS_STEAM_DECK` / `PRINT_TEXTURE_INFO` | `false` / `false` | Platform flags |
| `RUN_GLOBAL_INIT` | `false` (or `true` on full Root A boot) | Controls `GlobalInit()` / async prefab batch validation |
| `CWD` | `""` | Working directory |
| `Ents` | `{}` (pre-created global table) | Authoritative GUID -> `EntityScript` registry |
| `json_settings` | `"{}"` | Passed to `SetInstanceParameters(json_settings)` at `main.lua:493` |
| `_TRACEBACK` | `debug.traceback` | Error handler registered by engine |

#### Native Global C Functions & `bit` Library (Verified `[Mach-O]` + `[Live #17]`)

All **51** global C functions present in `_G` on the live dedicated server match our Mach-O inventory (24 Lua 5.1 base/package functions + 26 Klei C builtins + `tracked_assert`):

| Global Function / Table | Archive Sites | B5 Sites | Verified Contract & Exact Reference Vectors `[Live #17]` |
| --- | ---: | ---: | --- |
| **`bit`** (`band`, `bor`, `bnot`, `bxor`, `lshift`, `rshift`) | `151` | `8` distinct | **UNSIGNED 32-bit** (`0..4294967295`, 6 ops only, no `arshift`): `bnot(0)=4294967295`, `lshift(1,31)=2147483648`, `rshift(-1,1)=2147483647`, `band(-1,0xff)=255`. **Do NOT alias LuaJIT's signed `require("bit")` directly** (`bnot(0)=-1` breaks unsigned comparisons!); wrap or bind in Rust as `u32 as f64`. |
| **`toarrayornil(...)`** | `2` (`scheduler.lua:53`) | `1` | Returns **`nil`** iff ALL varargs are `nil` (`()` -> `nil`, `(nil)` -> `nil`, `(nil,nil)` -> `nil`); otherwise returns a sparse 1-indexed array with **`t.n == nil`** (`(false)` -> `{[1]=false}`, `(1,nil,3)` -> `{[1]=1,[3]=3}`, `(nil,20)` -> `{[2]=20}`). |
| **`toarray(...)`** | `4` (`debugprint.lua`, `popupmanager.lua`) | `0` (Root A: `4`) | Always returns a 1-indexed table with `t.n == nil` (`()` -> `{}`, `(1,nil,3)` -> `{[1]=1,[3]=3}`). |
| **`hash(str)` & `smallhash(str)`** | `38` / `17` | `6` / `14` (`recipe.lua:201`!) | **Identical** 32-bit **case-insensitive ASCII-lowercase SDBM** hash (`h = byte + (h << 6) + (h << 16) - h` mod $2^{32}$): `""->0`, `"a"->97`, `"axe"->809237966`, `"abc"/"ABC"->807794786`, `"wilson"/"WILSON"->75779832`, `"minotaur"->2248347495`, `"rook"->4011903417`, `"attack"->1932096648`, `"jump_atk_loop"->1877756252`. |
| **`anglediff(a, b)`** | `41` | `6` (mob brains!) | Single-precision `f32` signed difference **`a - b`** wrapped to `(-180, 180]` in degrees: `(0,90) -> -90.0000076`, `(90,0) -> 90`, `(350,10) -> -20.0000229`, `(10,350) -> 20.0000229`, `(0,180) -> 180`. |
| **`perlin(x, y, z)`** | `6` | `5` (`weather`, `caveweather`, `worldtemperature`) | 3D Ken Perlin Improved Noise mapped to `[0, 1]` (`0.5 + 0.5 * noise`): `(0,0,0) -> 0.5000000000`, `(0.1,0.2,0.3) -> 0.6756146244`, `(1.5,2.5,3.5) -> 0.5625000000`. |
| `kleiloadlua(path, manifest, ...)` | `8` | `0` (Root A: `6`) | Loads & compiles a Lua chunk from in-memory `scripts.zip` (raw `&[u8]`!). Used by `main.lua`'s custom `package.loaders`. |
| `kleifileexists(path, manifest, ...)` | `5` | `3` | Returns `bool` whether path exists in `scripts.zip` / virtual FS. |
| `walltime()` | `1` (`profiler.lua:3`) + `51` (`dst-mcp`) | `0` (`dst-mcp`: `51`) | High-resolution monotonic wall-clock seconds (`f64`). In deterministic sim mode, can return monotonic real time or simulated time. |
| `stringidsorter(a, b)` | `25` | `4` | Locale-independent deterministic string comparator (`a < b` byte/ASCII order; added by Klei because macOS locale sorting broke determinism). |
| `utf8char`, `utf8strlen`, `utf8substr`, `utf8strtoupper`, `utf8strtolower` | `~20` | UI/chat only | UTF-8 string helpers (`strings`/`textwidget`/`chat`). Trivially implemented in Rust `str`. |
| `string_search_subwords(...)` | `2` (`stringutil.lua:622`) | `0` (crafting filter) | Subword search helper (`stringutil.lua` has reference comment). |
| `tracked_assert(cond, msg)` | rare | `0` | Present in live `_G` C globals `[Live #17]`; alias to standard `assert`. |
| `createTable(narr, nrec)` | `0` | `0` | Direct `lua_createtable` wrapper (unused in build 768999). |
| `kleiregistermods`, `requireeventfile`, `VisitURL`, `getsize` | `1` / `1` / `53` / `0` | `0` / `1` / `5` / `0` | Mod/event-server/browser helpers (`VisitURL` = no-op; `requireeventfile` = stub/error if unused). |
| `net_*` constructors (15 types) | `938` | `265` | `net_bool`, `net_tinybyte`, `net_smallbyte`, `net_byte`, `net_shortint`, `net_ushortint`, `net_int`, `net_uint`, `net_float`, `net_hash`, `net_string`, `net_entity`, `net_bytearray`, `net_smallbytearray`, `net_ushortarray`. Signature: `net_X(guid, name, dirtyevent)`. |

### 2.5 LuaJIT 2.1 vs Patched Lua 5.1.4 Verdict

| Criterion | Patched LuaJIT 2.1 (`LJ_MAX_UPVAL = 120`) | Patched PUC Lua 5.1.4 / 5.1.5 (`LUAI_MAXUPVALUES = 160`) |
| --- | --- | --- |
| Script Load Coverage (`scripts.zip`) | **4,118 / 4,118** source files (`100%`; `nis/xbnyn.lua` unreachable) `[Bench #13]` | **4,118 / 4,118** source files (`100%`; `nis/xbnyn.lua` unreachable) `[Bench #13]` |
| Required Compiler Patch | `LJ_MAX_UPVAL = 120` in `lj_def.h` (strictly `< 127` to stay within `lj_record.c` trace IR limit; verified on 115-upvalue JIT hot loop `[Bench #13]`) | `LUAI_MAXUPVALUES = 160` in `luaconf.h` (exact Klei binary match) |
| Build Flags / Stdlib Shims | `LUAJIT_ENABLE_LUA52COMPAT` **MUST BE OFF**; add `string.gfind = string.gmatch`, `math.mod = math.fmod`, and **unsigned 32-bit `_G.bit`** (`u32 as f64`, NOT raw signed LuaJIT `bit`!) `[Live #17]` | Only need unsigned 32-bit `_G.bit` (6 bitwise funcs); all other stdlib matches out-of-box |
| Throughput (1,000 Hunger ents × 900 ticks via `mlua` `[Bench #13]`) | **`6.12 ms`** JIT=ON (**4,905× RT**); `22.3 ms` JIT=OFF (1,345× RT); 16-thread = **21,480× RT** | `46.8 ms` (**641× RT**) |
| Lua Heap Footprint (`[Bench #13]`) | **`2.92 MiB`** (1,000 Hunger ents) | `3.93 MiB` |
| Determinism & Parity Caveats | Hash iteration order (`pairs()`) differs from PUC Lua 5.1.4 (relevant to `ACTIONS` numeric IDs in `entityscript.lua:109`, though deterministic within VM); JIT can be toggled off (`jit.off()`) for debugging | Exact PUC Lua 5.1 hash/table order; libc `math.random` differs by OS unless overridden |
| **Recommendation** | **PRIMARY VM for `dst-lua`** (default backend for high-throughput RL & counterfactual branching) | **OPTIONAL parity reference** (`--features lua51` validation gate for differential trace debugging) |

---

## 3. Root A (Dedicated Startup) vs Root B (Incremental Gameplay Path)

### 3.1 Quantitative Dependency Surface by Stage [AST / Archive]

| Root / Stage | Reachable `.lua` Files | Distinct Native Singleton Methods (`TheSim`/`TheNet`/`TheShard`/etc.) | Distinct Native Entity Comp Methods (`Entity`/`Transform`/`AnimState`/`Physics`/`Map`/etc.) | `Entity:Add*` Constructors | Dynamic `require`/`loadfile` Sites | Key Unlocks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Root A — `main.lua` top-level only** | 259 | 314 | 389 | 23 | 18 | Full game module table load, skins/scrapbook/UI globals |
| **Root A — Dedicated (`main`+`gamelogic`, no `screens/`/`widgets/`)** | 344 | 318 | 397 | 20 | 19 | Headless server boot before prefab loading |
| **Root A — Full transitive (`main`+`gamelogic` + UI)** | 563 | 420 | 539 | 26 | 21 | Includes frontend screens/widgets |
| **Root B1 (Strict) — Entity + Scheduler + Hunger** | **12** | **22** | **61** | **1** (`AddTag` only; `AddNetwork` wrapped) | **0** | Minimal entity lifecycle, `DoPeriodicTask`, hunger ticks |
| **Root B1 (Core) — Full core runtime + Hunger** | **64** | **150** | **183** | **7** | **6** | `mainfunctions`, `simutil`, `stategraph`, `brain`, `update`, `entityscript` |
| **Root B2 — Wilson (`wilson`, `player_common`, `SGwilson`, `player_classified`)** | **326** | **235** | **294** | **14** | **7** | Player inventory, crafting, combat, locomotion, hunger/health/sanity, replicas |
| **Root B3 — Spider (`spider`, `spiderden`, `SGspider`, `spiderbrain`)** | **374** | **250** | **314** | **15** | **7** | First AI mob: Brain, StateGraph, `FindEntities`, melee combat, creep |
| **Root B4 — Overworld Resources & Combat** (`world`, `forest`, `forest_network`, twigs/grass/trees/rocks/berries/tools/armor/pig/tallbird/beefalo/butterfly/rook) | **654** | **308** | **421** | **20** | **7** | Complete Overworld foraging, crafting, light/darkness, kiting, rook collision |
| **Root B5 — Caves / Ruins / Ancient Guardian** (`cave`, `cave_network`, `minotaur`, `SGminotaur`, `minotaurbrain`, `pillar`, shadows, monkeys, `groundpounder`) | **703** | **310** | **424** | **20** | **7** | Full Overworld + Caves/Ruins + AG leap & pillar charge |
| **Root B6 — `dst-mcp` Client Runtime** (`modmain`, `combat_lua_runtime`, `ag_lua_runtime`, `map_unet_client`, `ui_map_oracle`, `control`) `[Sibling]` | 13 | 5 (`TheSim`/`TheNet`) | 10 (`Transform`/`AnimState`/`Physics`/`LightWatcher`/`Map`/`MiniMap`/`entity`) | 0 | 0 | Zero-cheat client policies + MapUNet fog-of-war oracle |
| *Archive Total (reference only)* | *4,118* | *648* | *795* | *42* | *26* | *Includes all DLC/events/frontend/worldgen* |

> **Key Insight:** Moving from **B4 (Overworld)** to **B5 (Caves/Ruins + Ancient Guardian)** adds **only 49 Lua files, 2 singleton methods, 3 entity component methods, and 0 new `Entity:Add*` constructors**! Once Wilson + Overworld contracts work, Caves and the Ancient Guardian require almost zero new native API surface (mainly `Light:EnableClientModulation`, `Map:SetUndergroundFadeHeight`, `Map:IsPointInVirtualRoomSet`, and `SoundEmitter:OverrideVolumeMultiplier` — 3 of which are cosmetic/trivial!).

### 3.2 Root A (`scripts/main.lua`) Sequential First-Blocker Trace

Starting from an empty Lua 5.1 state, `scripts/main.lua` blocks in strict top-to-bottom order on the following host services:

| Order | File:Line | Phase | Receiver / Dependency | Why It Blocks & How to Resolve |
| ---: | --- | --- | --- | --- |
| 1 | `main.lua:6` | Load | `os.time()` | Seeds `math.randomseed`; requires `os` table (`clock`/`date`/`difftime`/`time`) |
| 2 | `main.lua:88` | Load | `TheSim:ShouldInitDebugger()`, `TheNet:IsDedicated()`, `PLATFORM`, `CONFIGURATION` | **First native blocker**; set `CONFIGURATION="PRODUCTION"`, `TheSim:ShouldInitDebugger()->false`, `TheNet:IsDedicated()->true` |
| 3 | `main.lua:104` | Load | `TheSim:SetReverbPreset("default")` | Audio stub (no-op) |
| 4 | `main.lua:143` | Load (`require`) | `kleiloadlua(filename, manifest, modpath)`, `TheSim:GetFileModificationTime` | Custom `package.loaders` entry; replace with in-memory `scripts.zip` `&[u8]` loader |
| 5 | `main.lua:178` | Load | `strict.lua` -> `debug.getinfo(2, "S").what` | Enforces declared globals; host must register native globals from C/Rust (`what=="C"`) |
| 6 | `main.lua:181` | Load | `TheSim:LuaPrint(...)` | Print logger sink |
| 7 | `main.lua:186` | Load (`mainfunctions.lua:590`) | `TheSim:GetTickTime()` | **Load-time capture!** `local ticktime = GetTickTime()` — **MUST return `f32(1.0 / 30.0) as f64` (`0.033333335071802139`)** `[Live #17]`, NOT `f64(1/30)`! |
| 8 | `main.lua:193–194` | Load (`playerprofile.lua`) | `TheSim:GetPersistentString(...)` | Profile load callback; return `(false, "")` in headless sim |
| 9 | `main.lua:220–221` | Load (`tiledefs.lua`, `tilegroups.lua`) | `TileGroupManager:AddTileGroup`, `SetValidTileRange`, `AddValidTile`, `SetIsLandTileGroup`, `SetIsOceanTileGroup`, `SetIsImpassableTileGroup` | **Required for gameplay!** Populates tile-group classification used by `Map:IsPassableAtPoint` |
| 10 | `main.lua:225` | Load (`entityscript.lua:172`) | **`Entity.AddNetwork`** | **Load-time capture & monkey-patch** on mutable global table `_G.Entity` |
| 11 | `main.lua:234` | Load (`frontend.lua`) | `TheFrontEnd` / `TheInput` / `TheInputProxy` | Frontend graph; on dedicated server `main.lua:465` skips client-only init, but `main.lua:234` still `require`s `frontend.lua` unconditionally |
| 12 | `main.lua:261` | Load (`skins_defs_data.lua`) | `TheInventory:AddRestrictedBuildFromLua` (**4,480** calls!), `TheSim:AddTextureToStreamingGroup` (**141** calls!) | **7,100+ cosmetic startup calls!** In Root A, stub `TheInventory` & streaming groups as no-ops; in Root B, skip `skins_defs_data` entirely |
| 13 | `main.lua:270, 560` | Load | `TheSystemService:SetStalling(bool)` | Stub (no-op) |
| 14 | `main.lua:448` | `ModSafeStartup()` | `TheSim:CreateEntity()`, `Entity:GetGUID()`, `Ents` | Creates `TheGlobalInstance` |
| 15 | `main.lua:493` | Load | `json_settings` -> `SetInstanceParameters` | Pass `"{}"` |
| 16 | `gamelogic.lua:30–72` | `Start()` -> `gamelogic` | `TheNet:IsDedicated()`, `TheSim:SetRenderPassDefaultEffect`/`SetErosionTexture`/`SetHoloTexture`, `LoadingWidget` | Visual stubs; dedicated branch (`TheNet:IsDedicated() == true`) skips `MainScreen` & `CancelTip` |

### 3.3 Root B Stage B1 (`Entity -> Hunger`) Minimal Restricted-Loader Contract

To execute the minimal scenario (load `EntityScript` + `Scheduler` + `Hunger`, construct one entity, advance 900 ticks, assert hunger decrement and task cancellation on `inst:Remove()`), **no frontend, skins, strings, or worldgen modules are needed**. Exact sequential requirements:

| Order | Module / Phase | Native / Host Dependency Required | Notes |
| ---: | --- | --- | --- |
| 1 | Boot globals | `Ents = {}`, `NumEnts = 0`, `UpdatingEnts = {}`, `NewUpdatingEnts = {}`, `StaticUpdatingEnts = {}`, `WallUpdatingEnts = {}`, `NewWallUpdatingEnts = {}`, `PhysicsCollisionCallbacks = {}` | Mirrors `mainfunctions.lua` + `update.lua` registries |
| 2 | Core Lua utilities | `class`, `vector3`, `vecutil`, `vec3util`, `mathutil` (`math.clamp`), `util/sourcemodifierlist`, `constants` (`FRAMES = 1/30`), `tuning` | Pure Lua — zero native calls on load |
| 3 | Native clocks & C builtins | `TheSim:GetTickTime()` (**`f32(1.0/30.0) as f64` = `0.033333335071802139`** `[Live #17]`), `TheSim:GetTick()`, `TheSim:GetStaticTick()`, `TheSim:ProfilerPush`/`Pop` (no-ops), `toarrayornil(...)` | `scheduler.lua:53` calls `toarrayornil(...)` on the **first** `DoPeriodicTask`! |
| 4 | `scheduler.lua` | `GetTick`, `GetStaticTick`, `GetTickTime` (defined via `TheSim`) | Instantiates global `scheduler` & `staticScheduler` |
| 5 | `entityscript.lua` | Mutable `_G.Entity` table containing `Entity.AddNetwork`, `Entity.GetGUID`, `Entity.IsValid`, `Entity.Retire`, `Entity.AddTag`/`RemoveTag`/`HasTag`/`HasAnyTag`/`HasAllTags`, `Entity.SetInLimbo`, `Entity.SetParent`/`GetParent`, `Entity.Hide`/`Show`/`IsVisible`, `Entity.IsAwake` | `entityscript.lua:172` captures `Entity.AddNetwork` on load; `EntityScript` ctor calls `entity:GetGUID()` and `GetTime()` |
| 6 | `mainfunctions.lua` (or minimal lifecycle shim) | `TheSim:CreateEntity()` -> `Entity` userdata with unique monotonic `GUID`; `OnRemoveEntity(guid)` called on `entity:Retire()` | `inst:Remove()` calls `entity:Retire()`, which invokes `OnRemoveEntity(guid)` -> `ent:KillTasks()` -> cancels `Hunger.updatetask` |
| 7 | `components/hunger.lua` | `inst.replica.hunger:SetMax(max)` and `SetCurrent(current)` (either real `components/hunger_replica.lua` + `player_classified` netvars, or Stage-B1 replica stub), plus `ProfileStatsSet` (no-op) | `Hunger` uses `Class` property setters (`onmax`, `oncurrent`) firing immediately inside `Hunger` constructor! |
| 8 | Tick driver (`update.lua`) | Advance `TheSim:GetTick()` from `0..N`, call `Update(1/30)` (runs `RunScheduler(i)`, `UpdatingEnts`, `SGManager`, `BrainManager`) | Hunger ticks every `math.ceil((t + 1.0) / (1/30) - 0.0001)` = 30 ticks; canceling via `inst:Remove()` leaves 0 pending callbacks |

**Bounded First-Entity Estimate:** Only **2 native classes** (`TheSim` [6 methods] + `Entity` [15 methods]) and **1 custom C builtin** (`toarrayornil`) are needed to boot and tick an unmodified `EntityScript` + `Scheduler` + `Hunger` entity with real `Remove()` cancellation! Adding `Transform` (4 methods), `net_*` (3 methods across 15 types), `AnimState` (12 core methods), `Physics` (20 core methods), `TheSim:FindEntities`, and `Map` (20 native methods + Lua `components/map.lua`) unlocks **Stages B2 -> B5** completely.

### 3.4 Conditional Mode Branches (Server vs Client vs Shard) [AST / Archive]

Scripts branch heavily on runtime role flags. Our headless authoritative simulator must expose a consistent dedicated-server configuration:

| Branch Guard | Archive Sites | B5 Sites | Root A Ded Sites | Authoritative Headless Sim Value |
| --- | ---: | ---: | ---: | --- |
| `TheWorld.ismastersim` | 3,063 | 390 | 179 | **`true`** (set by `prefabs/world.lua` from `TheNet:GetIsServer()`) |
| `TheNet:IsDedicated()` | 681 | 95 | 60 | **`true`** (skips HUD, audio, client FX, frontend widgets!) |
| `BRANCH` | 157 | 63 | 51 | **`"release"`** |
| `PLATFORM` | 140 | 22 | 59 | **`"LINUX_STEAM"`** (or `"OSX_STEAM"`) |
| `TheNet:GetIsServer()` | 28 | 13 | 20 | **`true`** |
| `TheNet:GetServerIsClientHosted()` | 28 | 9 | 8 | **`false`** (pure dedicated server; set `true` only if mimicking hosted-client local player) |
| `TheWorld.has_ocean` | 24 | 10 | 2 | **`true`** (Overworld `forest`), **`false`** (Caves `cave`) |
| `TheNet:GetIsClient()` | 20 | 10 | 12 | **`false`** |
| `CONFIGURATION` | 10 | 6 | 10 | **`"PRODUCTION"`** |
| `TheWorld.ismastershard` / `TheShard:IsMaster()` | 14 | 4 | 10 | **`true`** (Overworld Master shard), **`false`** (Caves Secondary shard) |
| `TheShard:IsSecondary()` | 5 | 2 | 2 | **`false`** (Overworld), **`true`** (Caves) |
| `TheNet:GetIsMasterSimulation()` | 3 | 2 | 2 | **`true`** |

### 3.5 Unresolved Dynamic Calls & Requires [AST / Archive]

Per `RUNTIME_PLAN.md` §1, dynamic call sites are tracked separately rather than guessed:
- **Dynamic `require` / `loadfile` / `kleiloadlua` sites in B5 (`7` sites total):**
  - `scripts/mainfunctions.lua:176, 284, 304` — `LoadPrefabFile`, `LoadAchievements`, `LoadHapticEffects` (`loadfile(filename)`).
  - `scripts/dlcsupport.lua:29, 61, 77` — DLC string/script override loader (`loadfile`).
  - `scripts/map/static_layout.lua:41` — dynamic `require` of static layout modules during map load.
  - Additional **12** sites in Root A dedicated startup: `main.lua:143` (module loader), `mods.lua:306,345,555`, `modindex.lua:608,1123`, `modutil.lua:162,168,171`, `reload.lua:74`, `consolecommands.lua:1937`, `debugcommands.lua:4079`.
- **Dynamic computed native indexing (`NativeObj[expr](...)`) in B5:** **0 sites**. All native method invocations in gameplay stages B1–B5 use static method identifiers.
- **Dynamic entity component/SG/brain loads:** `EntityScript:AddComponent(name)` (`require("components/"..name)`), `SetStateGraph(name)` (`require("stategraphs/"..name)`), `SpawnPrefab(name)` (looks up `Prefabs[name]`). All resolve deterministically against `scripts.zip` at runtime.

---

## 4. Authoritative Native Binding Surface (70 Mach-O `Lunar<T>` Classes)

### 4.1 The `Lunar<T>` Class-Table Architecture & Load-Time Captures [Mach-O / AST]

Scanning `__DATA,__data` in `dontstarve_dedicated_server_nullrenderer` reveals that every C++ Lua proxy uses **32-byte `Lunar<T>::RegType` entries** preceded at `-16` bytes by `Lunar<T>::className`. In total, the server binary registers **70 `Lunar<T>` classes exposing 1,512 C++ methods**.

Crucially, `Lunar<T>::Register(L)` creates:
1. A **mutable global table** `_G[ClassName]` populated with C function closures for every method (and for `Entity`, also dynamically populated with all 41 `Add<Component>` constructors!).
2. A userdata metatable whose `__index` points directly to `_G[ClassName]`.

Because Lua scripts capture and overwrite fields on `_G[ClassName]` **at load time**, our `dst-lua` Rust host **must** implement this exact table layout (using `mlua` userdata whose metatable `__index` delegates to a mutable `_G.<ClassName>` Lua table).

#### Complete Archive-Wide Load-Time Captures & Lua Monkey-Patches on Native Classes `[AST]`

| Native Class | File:Line | What Lua Does at Load Time | Impact on `dst-lua` |
| --- | --- | --- | --- |
| **`Entity`** | `scripts/entityscript.lua:172–206` | Captures `local AddNetworkProxy = Entity.AddNetwork` and replaces `function Entity:AddNetwork()` to attach `inst.actionreplica` netvars & dirty listeners | **Mandatory (B1+):** `_G.Entity` must exist and be mutable before `require("entityscript")` |
| **`Map`** | `scripts/components/map.lua:3–8` + entire file | Captures `local _SetTile = Map.SetTile`, wraps `function Map:SetTile()` to push `"onterraform"`, calls `TheSim:RegisterFindTags({"walkableplatform"})` at line 37, and injects **110 Lua methods** onto `_G.Map` (incl. `IsPassableAtPoint`, `IsAboveGroundAtPoint`, `CanDeployAtPoint`, `FindVisualNodeAtPoint`, `GetTopologyIDAtPoint`)! | **Mandatory (B2+):** `_G.Map` must be mutable; loading `components/map.lua` automatically supplies all 110 Lua `Map:*` methods on top of ~25 native C++ methods! |
| **`Map`** (event) | `scripts/components/quagmire_map.lua:3,9` | Injects `IsFarmableSoilAtPoint`, `CanTillSoilAtPoint` onto `Map` | Excluded (Quagmire event only) |
| **`TheSim`** | `scripts/components/map.lua:37`, `playercontroller.lua:1798,2091`, `aoeutil.lua:181,195,325` (+20 prefabs) | Calls `TheSim:RegisterFindTags(must, cant, oneof)` at chunk top level (`26` sites archive-wide) | **Mandatory (B2+):** `TheSim:RegisterFindTags` must work during `require(...)` before any world exists |
| **`TileGroupManager`** | `scripts/tilegroups.lua:80–160` | Calls `AddTileGroup`, `SetValidTileRange`, `AddValidTile`, `SetIsLandTileGroup`, `SetIsOceanTileGroup`, `SetIsImpassableTileGroup` at chunk top level | **Mandatory (B2+):** Must be live before `require("tilegroups")` |
| **`SoundEmitter` & `Sim`** | `scripts/debugsounds.lua:4–8, 153` | Captures & wraps `PlaySound`, `KillSound`, `KillAllSounds`, `SetParameter`, `SetVolume`, `Sim.SetListener` | Only if `SOUNDDEBUG_ENABLED` (false in production) |
| **`bit` & `hash`** | `scripts/scrapbookpartitions.lua:80–83` | Captures `bit.band`, `bit.bor`, `bit.bnot`, `hash` as upvalues at load time | `_G.bit` and `_G.hash` must exist before `require` |
| **`GetTime`** | `scripts/components/freezefx.lua:16` | Captures `local gettime = GetTime` at load time | `GetTime` must be defined before loading components |

*(Note: `components/follower.lua`, `widgets/image.lua`, `widgets/mapwidget.lua`, and `widgets/nineslice.lua` define local Lua `Class`es named `Follower`/`Image`/`MapWidget`/`NineSlice` — those are distinct Lua classes, not monkey-patches of the C++ `Lunar<T>` tables.)*

### 4.2 Complete Classification of All 70 Mach-O `Lunar<T>` Classes

| Tier | Class (Mach-O Name -> Lua Access) | Mach-O Methods | Used in B5 (Native) | Responsibility in `dst-rust-sim` |
| --- | --- | ---: | ---: | --- |
| **Tier 1 (Core Sim)** | `Sim` (`TheSim`) | 219 | 78 | Clocks (`GetTick`/`GetTickTime`/`GetStaticTick`), `CreateEntity`, `FindEntities`/`CountEntities`/`RegisterFindTags`/`FindEntities_Registered`/`FindFirstEntityWithTag`, `GetLightAtPoint`/`SetAmbientColour`, `WorldPointInPoly`, `LoadPrefabs`, `DecodeAndUnzipString`, persistent-string I/O |
| **Tier 1** | `Entity` (`inst.entity`) | 43 + 41 `Add*` | 50 (incl. 20 `Add*`) | GUID, validity/retire, tags (`Add`/`Remove`/`Has`/`HasAny`/`HasAll`), parenting (`SetParent`/`GetParent`), space transforms (`LocalToWorldSpace`/`WorldToLocalSpace`), visibility (`Show`/`Hide`/`IsVisible`), sleep/limbo (`IsAwake`/`SetCanSleep`/`SetInLimbo`), `SetPristine`, `CallPrefabConstructionComplete`, `Add<Comp>` factory |
| **Tier 1** | `Transform` (`inst.Transform`) | 29 | 18 | 3D position (`GetWorldPosition`/`SetPosition`), yaw rotation (`GetRotation`/`SetRotation`), scale, facing model (`SetFourFaced`/`SixFaced`/`EightFaced`/`TwoFaced`/`NoFaced`), platform attachment |
| **Tier 1** | `AnimState` (`inst.AnimState`) | 111 | 65 (18 gameplay-active) | Virtual `anim.bin` playback clock (`PlayAnimation`, `PushAnimation`, `SetBank`, `SetBuild`, `AnimDone`, `IsCurrentAnimation`, `GetCurrentAnimationLength`/`Time`/`Frame`/`NumFrames`, `SetTime`/`SetFrame`/`SetPercent`/`SetDeltaTimeMultiplier`, `Pause`/`Resume`, `GetBuild`); remaining ~47 visual tint/bloom/layer/symbol setters are cheap metadata/no-ops |
| **Tier 1** | `Physics` (`inst.Physics`) | 46 | 32 | Rigid body & motor (`SetCapsule`/`Cylinder`/`Sphere`, `SetMass`, `SetDamping`, `SetFriction`, `SetRestitution`, `SetCollisionGroup`/`Mask`/`CollidesWith`/`ClearCollidesWith`, `SetMotorVel`/`Override`/`External`, `SetVel`, `Stop`, `Teleport`, `GetVelocity`/`GetMotorVel`/`GetMotorSpeed`/`GetRadius`/`GetMass`, `SetCollisionCallback`, `SetActive`/`IsActive`, `CheckGridOffset`) |
| **Tier 1** | `Map` (`TheWorld.Map`) | 96 (+110 Lua) | 30 native (+107 Lua) | Tile grid (`GetSize`, `GetTile`, `SetTile`, `GetTileAtPoint`, `GetTileCoordsAtPoint`, `GetTileXYAtPoint`, `GetTileCenterPoint`, `IsVisualGroundAtPoint`, `IsNotValidGroundAtPoint`, `GetNodeIdAtPoint`, `GetEntitiesOnTileAtPoint`, `AddTileCollisionSet`, `GetRandomPointsForSite`, `RepopulateNodeIdTileMap`, `RetrofitNavGrid`, `CalcTotalSeeableTiles`, save/encode strings) |
| **Tier 1** | `TileGroupManager` | 17 | 4 (+6 in `tilegroups.lua`) | Tile category bitsets (`AddTileGroup`, `SetValidTileRange`, `AddValidTile`, `AddInvalidTile`, `IsLandTile`, `IsOceanTile`, `IsInvalidTile`, `IsImpassableTile`) — directly called by Lua `components/map.lua`! |
| **Tier 1** | `Pathfinder` (`TheWorld.Pathfinder`) | 12 | 7 | `SubmitSearch`, `GetSearchStatus`, `GetSearchResult`, `KillSearch`, `IsClear`, `GetPathTileIndexFromPoint`, `HasStaticHoppablePlatform`, wall grid (`AddWall`/`RemoveWall`) |
| **Tier 1** | `Light` (`inst.Light`) | 14 | 9 | `Enable`/`IsEnabled`, `SetRadius`/`GetRadius`/`GetCalculatedRadius`, `SetFalloff`/`GetFalloff`, `SetIntensity`/`GetIntensity`, `SetColour`/`GetColour` |
| **Tier 1** | `LightWatcher` (`inst.LightWatcher`) | 8 | 8 | All 8 methods: `IsInLight`, `GetTimeInLight`, `GetTimeInDark`, `SetLightThresh`, `SetDarkThresh`, `SetMinLightThresh`, `GetLightValue`, `GetLightAngle` + `enterlight`/`enterdark` events |
| **Tier 1** | `Network` (`inst.Network`) | 18 | 11 | `SetClassifiedTarget`, `GetUserID`, `GetClientName`, `SetPlayerAge`/`GetPlayerAge`, `AddUserFlag`/`RemoveUserFlag`/`GetUserFlags`, `GetPlayerColour`, `GetNetworkID`, `SetPlayerEquip`/`Skin`/`SkillSelection` |
| **Tier 1** | `net_*` (15 classes) | 45 (`3 × 15`) | 45 | All 15 netvar classes (`net_bool`, `net_tinybyte`, `net_smallbyte`, `net_byte`, `net_shortint`, `net_ushortint`, `net_int`, `net_uint`, `net_float`, `net_hash`, `net_string`, `net_entity`, `net_bytearray`, `net_smallbytearray`, `net_ushortarray`): `set`, `set_local`, `value` |
| **Tier 1** | `NetworkProxy` (`TheNet`) | 214 | 90 (~20 core) | Server/client role predicates (`IsDedicated`, `GetIsServer`, `GetIsClient`, `GetIsMasterSimulation`, `GetServerIsClientHosted`, `IsServerPaused`, `GetPVPEnabled`, `GetServerGameMode`, `GetUserID`, `GetClientTable`/`ForUser`, `GetSessionIdentifier`, `IsOnlineMode`), RPC dispatch hooks (`SendRPCToServer` for B6); rest are lobby/chat/voting stubs |
| **Tier 1** | `ShardProxy` (`TheShard`) | 9 | 5 | `GetShardId`, `IsMaster`, `IsSecondary`, `SetSecondaryLoading`, `StartMigration` |
| **Tier 1** | `GroundCreep` & `GroundCreepEntity` | 9 + 1 | 6 + 1 | `OnCreep`, `SetRadius`, `GetTriggeredCreepSpawners`, `FastForward`, `GetAsString`/`SetFromString` (spider web slow & den alerts!) |
| **Tier 1** | `RoadManager` | 10 | 7 | `IsOnRoad`, `BeginRoad`, `AddControlPoint`, `GenerateQuadTree` (road speed bonus in `locomotor.lua`!); visual strip/VB methods are no-ops |
| **Tier 1 (B6/Fog)** | `MapExplorer` & `MiniMap` & `MiniMapEntity` | 13 + 18 + 12 | 7 + 5 + 8 | Fog-of-war grid (`RevealArea`, `RevealEntity`, `IsTileSeeable`, `GetSeeableTileCount`, `EnableUpdate`, `RecordAllMaps`/`LearnAllMaps`) for `CanSeePointOnMiniMap` and MapUNet client runtime; `MiniMapEntity:SetIcon`/`SetEnabled`/`SetPriority`/`SetRestriction` |
| **Tier 1 (Minor)** | `Follower` (`inst.Follower`), `PhysicsWaker` | 4 + 3 | 2 + 0 | `FollowSymbol`, `SetOffset`, `StopFollowing`, `IsFollowing` (equipment/FX attachment; position fallback); `PhysicsWaker` (`StartWakeTests`/`StopWakeTests`) |
| **Tier 2 (Stubs)** | `SoundEmitter` (`10`), `DynamicShadow` (`2`), `StaticShadow` (`1`), `ShadowManager` (`2`), `MapLayerManager` (`7`), `WaveComponent` (`6`), `VFXEffect` (`34`), `ParticleEmitter` (`23`), `Label` (`7`), `DebugRender` (`11`), `PostProcessor` (`19`), `EnvelopeManager` (`3`), `FontManager` (`1`), `ShadeRenderer` (`14`), `SystemService` (`21`), `InventoryProxy` (`99`), `ItemServerProxy` (`22`), `ManifestManager` (`4`), `AccountManager` (`17`), `GameService` (`2`), `HapticsLuaProxy` (`10`), `GraphicsOptions` (`21`), `TwitchOptions` (`19`), `RawImgui` (`1`) | 356 | ~30 | Audio, shadows, particle shaders, skins/storefront, achievements, haptics. Implement as lightweight no-op / minimal state stubs (`SoundEmitter:PlayingSound` -> `false`, `TheInventory:CheckOwnership` -> `false`). |
| **Tier 3 (Excluded)** | `InputProxy` (`33`), `UITransform` (`15`), `Image` (`11`), `ImageWidget` (`17`), `TextWidget` (`18`), `TextEditWidget` (`10`), `NineSlice` (`17`), `MapWidget` (`13`), `VideoWidget` (`9`), `WorldSimActual` (`63`), `MapGenSim` (`8`) | 214 | 0 (in headless B5) | Client UI widgets & offline worldgen (`WorldSim`). Excluded from headless gameplay; `dst-world` loads pregenerated saves/`.npz` maps instead. |

### 4.3 Complete `Entity:Add*` Native Component Constructor Inventory [AST]

All **41** `inst.entity:Add<Component>()` constructors found across `scripts.zip` (note `AddTag` is a tag method, not a component constructor):

| Category | Constructors (`scripts.zip` Total Sites / Stage B5 Sites) | `dst-lua` Handling |
| --- | --- | --- |
| **Tier 1 — Core Entity Components (11)** | `AddTransform` (`2578` / `87`), `AddAnimState` (`2158` / `72`), `AddNetwork` (`1962` / `56` — wrapped in `entityscript.lua`!), `AddPhysics` (`119` / `20`), `AddLight` (`198` / `5`), `AddLightWatcher` (`7` / `1`), `AddFollower` (`254` / `28`), `AddMiniMapEntity` (`384` / `11`), `AddGroundCreepEntity` (`5` / `1`), `AddClientSleepable` (`8` / `3`), `AddPhysicsWaker` (`2` / `0`) | Real Rust component handle attached to `Entity`, also bound as `inst.<CompName>` by `EntityScript` / native setter |
| **Tier 1 — World / Player Singletons (6)** | `AddMap` (`1` / `1`), `AddPathfinder` (`1` / `1`), `AddGroundCreep` (`1` / `1`), `AddMapExplorer` (`1` / `1`), `AddMiniMap` (`1` / `1`), `AddRoadManager` (`1` / `1`) | Attached to `TheWorld` / `player_classified` / `TheWorld.minimap` |
| **Tier 2 — Headless No-Op Stubs (16)** | `AddSoundEmitter` (`1186` / `38`), `AddDynamicShadow` (`215` / `10`), `AddVFXEffect` (`55` / `0`), `AddDebugRender` (`7` / `5`), `AddLabel` (`5` / `0`), `AddWaveComponent` (`3` / `1`), `AddShadowManager` (`1`), `AddEnvelopeManager` (`1`), `AddPostProcessor` (`1`), `AddFontManager` (`1`), `AddMapLayerManager` (`1`), `AddShardNetwork` (`1`), `AddShardClient` (`1` / `1`), `AddServerNonSleepable` (`1`), `AddGraphicsOptions` (`1`), `AddTwitchOptions` (`1`), `AddAccountManager` (`1`) | Return lightweight stub userdata (and bind `inst.<CompName>`) |
| **Tier 3 — Client UI Only (7)** | `AddImage` (`2`), `AddUITransform` (`2`), `AddImageWidget` (`2`), `AddTextEditWidget` (`2`), `AddNineSlice` (`1`), `AddTextWidget` (`1`), `AddVideoWidget` (`1`) | Excluded on headless path |

> **Important `Entity:Add*` Contract:** In DST, calling `inst.entity:AddTransform()` both returns the `Transform` userdata **and** assigns `inst.Transform = <userdata>` (or callers do `inst.entity:AddTransform()` ignoring the return value and immediately access `inst.Transform:SetPosition(...)`!). Verify this side effect: `inst.entity:AddX()` **must** set `Ents[guid][X] = component_userdata` (as well as returning it)! Let's double check: in `prefabs/spider.lua`, `inst.entity:AddTransform()` is called as a statement with its return value discarded, and subsequent lines use `inst.Transform:SetFourFaced()`. Thus **`Entity:Add<Comp>()` MUST populate `Ents[self.guid].<Comp>` (when `Ents[guid]` exists) AND return the userdata!**

### 4.4 Critical Multi-Return Arities & Signature Gotchas [AST / Mach-O]

Getting return arity wrong silently turns `y` or `z` into `nil` and causes Lua arithmetic crashes. Every multi-return native method verified across `scripts.zip`:

| Class | Method | Return Arity | Return Tuple Semantics | B5 Sites |
| --- | --- | :---: | --- | ---: |
| `Transform` | `GetWorldPosition()` | **3** | `x, y, z` (`f64`, world space) | 828 |
| `Transform` | `GetLocalPosition()` / `GetPredictionPosition()` | **3** | `x, y, z` | 2 |
| `Transform` | `GetScale()` | **3** | `sx, sy, sz` | 4 |
| `Transform` | `GetRotation()` | **1** | `deg` (`f64`, degrees in `(-180, 180]`) | 97 |
| `Entity` | `LocalToWorldSpace(x, y, z)` / `WorldToLocalSpace(x, y, z)` / `LocalToWorldSpaceIncParent(x, y, z)` | **3** | `x, y, z` | 20 |
| `Physics` | `GetVelocity()` | **3** | `vx, vy, vz` (world space, units/s) | 11 |
| `Physics` | `GetMotorVel()` | **3** | `vx, vy, vz` (local space, units/s) | 3 |
| `Map` | `GetSize()` | **2** | `width_tiles, height_tiles` | 16 |
| `Map` | `GetTileCenterPoint(tx, ty)` **OR** `(wx, wy, wz)` | **3** | `cx, 0, cz` (**2-arg tile coords AND 3-arg world coords overload!** See `#14`) | 15 |
| `Map` | `GetTileCoordsAtPoint(x, y, z)` | **2** | `tx, ty` (integer tile coords) | 7 |
| `Map` | `GetTileXYAtPoint(x, y, z)` | **2** | `tx, ty` (0-indexed tile coords used by `MapExplorer:IsTileSeeable`) | 2 |
| `Map` | `GetRandomPointsForSite(x, y, z, ...)` | **2** | `rx, rz` (world X/Z) | 7 |
| `Map` | `GetVirtualRoomSetOriginInTiles(...)` | **2** | `tx, ty` | 1 |
| `Pathfinder` | `GetPathTileIndexFromPoint(x, y, z)` | **2** | `px, pz` (1u wall-grid coordinates) | 2 |
| `AnimState` | `GetSymbolPosition(sym, ox, oy, oz)` | **3** | `x, y, z` (world position of anim symbol) | 0 (archive: 18) |
| `AnimState` | `GetVisualBB()` | **4** | `minx, miny, maxx, maxy` | 0 (archive: 5) |
| `AnimState` | `GetMultColour()` / `GetAddColour()` / `GetSymbolMultColour()` | **4** | `r, g, b, a` | 10 |
| `AnimState` | `GetSymbolOverride(sym)` | **2** | `build, symbol` (or `nil`) | 1 |
| `TheSim` | `GetLightAtPoint(x, y, z)` | **1** | scalar luminance `l` (`f64`, checked against `TUNING.DARK_CUTOFF`!) | 6 |
| `TheSim` | `GetAmbientColour()` | **3** | `r, g, b` | 0 (archive: 1) |
| `TheSim` | `FindEntities(x, y, z, r, must, cant, oneof)` | **1** | 1-indexed Lua array `{EntityScript, ...}` sorted ascending by distance | 228 |
| `TheSim` | `CountEntities(x, y, z, r, must, cant, oneof)` | **1** | integer count | 39 |
| `TheSim` | `RegisterFindTags(must, cant, oneof)` | **1** | opaque integer handle (permanent; no `UnregisterFindTags` exists!) | 3 (archive: 26) |
| `TheSim` | `GetScreenPos(x, y, z)` / `ProjectScreenPos(x, y)` | **2–3** | screen/world coords (client UI) | 4 |

---

## 5. Host-to-Lua Callbacks, Engine Events & Tick-Loop Hot Paths

### 5.1 Host-to-Lua Global Entrypoints (`mainfunctions.lua`, `update.lua`, `physics.lua`)

Recovered contiguously from the server binary (`[Mach-O]`) and verified against exact Lua definitions (`[AST]`):

| Host-to-Lua Callback | Lua Definition | Exact Parameters | Trigger & Role in `dst-sim` |
| --- | --- | --- | --- |
| `Start()` | `mainfunctions.lua:1439` | `()` | Called once after `scripts/main.lua` finishes (Root A boot only) |
| `StaticUpdate(dt)` | `update.lua:169` | `(dt)` | Advances `staticScheduler` (runs even while sim paused) |
| **`Update(dt)`** | `update.lua:224` | `(dt)` (`1/30`) | **Primary simulation tick:** (1) `RunScheduler(i)` catchup, (2) `StaticComponentUpdates`, (3) `UpdatingEnts` `cmp:OnUpdate(dt)` + merge `NewUpdatingEnts`, (4) `SGManager:Update(i)` + `BrainManager:Update(i)` |
| `PostUpdate(dt)` | `update.lua:141` | `(dt)` | `EmitterManager:PostUpdate()` + `UpdateLooper_PostUpdate()` |
| `WallUpdate(dt)` | `update.lua:33` | `(dt)` | RPC queue processing, `SetActiveAreaCenterpoint`, `WallUpdatingEnts`, mixer/camera/input/FE (on headless sim: RPC queue + `WallUpdatingEnts` only) |
| `PostPhysicsWallUpdate(dt)` | `update.lua:148` | `(dt)` | `walkable_platform_manager:PostUpdate(dt)` (boat platforms) |
| **`OnPhysicsCollision(...)`** | `physics.lua:5` | `(guid1, guid2, ax, ay, az, bx, by, bz, nbx, nby, nbz, lifetime_frames)` | Looks up `PhysicsCollisionCallbacks[guid1]` and `[guid2]` and invokes `cb(entA, entB, ...)` (drives AG/Rook pillar charge destruction & stun!) |
| **`PushEntityEvent(guid, ev, data)`** | `mainfunctions.lua:571` | `(guid, event_name, data)` | Generic C++ -> entity `inst:PushEvent(event, data)` bridge (used by `AnimState`, `LightWatcher`, `net_*` dirty events) |
| **`OnEntitySleep(guid)`** | `mainfunctions.lua:695` | `(guid)` | Pushes `"entitysleep"`, calls `inst:OnEntitySleep()`, disables brain, hibernates SG & emitter, clears `inst.sleepstatepending = nil`, calls `cmp:OnEntitySleep()` |
| **`OnEntityWake(guid)`** | `mainfunctions.lua:724` | `(guid)` | Pushes `"entitywake"`, calls `inst:OnEntityWake()`, enables brain & wakes SG (if `not inst:IsInLimbo()`), clears `inst.sleepstatepending = nil`, wakes emitter, calls `cmp:OnEntityWake()` |
| `OnPhysicsWake(guid)` / `OnPhysicsSleep(guid)` | `mainfunctions.lua:758, 773` | `(guid)` | Calls `inst:OnPhysicsWake/Sleep()` and component equivalents |
| **`OnRemoveEntity(guid)`** | `mainfunctions.lua:526` | `(entityguid)` | Invoked synchronously by `Entity:Retire()`! Clears `PhysicsCollisionCallbacks[guid]`, unregisters `BrainManager`/`SGManager`, calls `ent:KillTasks()`, decrements `NumEnts`, clears `Ents[guid]` and all `*UpdatingEnts[guid]` |
| `RemoveEntity(guid)` | `mainfunctions.lua:559` | `(guid)` | Engine-initiated despawn -> calls `inst:Remove()` (unless `inst.delayclientdespawn`) |
| `ExecuteConsoleCommand(fnstr, guid, x, z)` | `mainfunctions.lua:2185` | `(fnstr, guid, x, z)` | Console/debug evaluation hook |
| `OnFilesLoaded()` / `OnUpdatePurchaseStateComplete()` | `gamelogic.lua:1235, 1224` | `()` | Startup async load completions (Root A only) |
| `SimReset(params)` / `OnNetworkDisconnect(...)` / `ProcessJsonMessage(msg)` / `Networking_*` / `DisplayError(err)` | `mainfunctions.lua`, `networking.lua` | varies | Session reset, disconnect, chat/announcement, error display |

> **Critical Lifecycle & Within-Tick Ordering Invariants (`[Live #17]`):**
> 1. **`sleepstatepending`:** When `CreateEntity()` constructs an `EntityScript`, it sets `self.sleepstatepending = true` (`entityscript.lua:221`), which **defers Brain startup** until the engine delivers the initial `OnEntityWake(guid)` (or `OnEntitySleep(guid)`) during step 7 (post-`PostUpdate`) of the spawn tick!
> 2. **Exact Within-Tick Engine Order (`[Live #17]`):** `WallUpdate` -> Bullet `1/60s` substeps (firing `OnPhysicsCollision` **before** `Update`!) -> `PostPhysicsWallUpdate` -> `Update(dt32)` (`RunScheduler` -> `StaticComponentUpdates` -> `UpdatingEnts` -> `SGManager:Update` [timeline/timeout/onupdate then `UpdateEvents`] -> `BrainManager:Update`) -> **native `AnimManager` step (AFTER `Update`, BEFORE `PostUpdate`, firing `PushEntityEvent("animover"/"animqueueover")` which buffers into `SGManager.haveEvents` for `T+1`!)** -> `PostUpdate` -> `OnEntityWake`/`OnEntitySleep`/deferred `OnRemoveEntity`.
> 3. **Startup Callback Caching (`[Live #17]`):** C++ caches the `Update`, `PostUpdate`, `StaticUpdate`, and `WallUpdate` Lua closures at boot; mutating `_G.Update` after startup does not intercept engine ticks.
> 4. **Critical `GetTickTime()` Float32 Precision (`[Live #17]`):** `TheSim:GetTickTime()` returns **`(1.0_f32 / 30.0_f32) as f64` (`0.033333335071802139`)**, strictly greater than Lua's `FRAMES = 1/30` (`0.033333333333333333`). This guarantees `SGManager:Sleep`'s `math.floor(tick + k * FRAMES / GetTickTime()) + 1 == tick + k` (exact, zero `+1` drift).

### 5.2 `net_*` Dirty-Event Contract & Engine-Pushed Events

From `scripts/netvars.lua` and archive-wide listener analysis (`[AST]`):
- Every `net_X(guid, name, dirtyevent)` registers a typed network variable on entity `guid` (`net_bool`, `net_tinybyte` [3b], `net_smallbyte` [6b], `net_byte` [8b], `net_shortint` [16s], `net_ushortint` [16u], `net_int` [32s], `net_uint` [32u], `net_float` [f32], `net_hash` [u32 hash], `net_string`, `net_entity` [EntityScript ref], `net_bytearray`/`net_smallbytearray`/`net_ushortarray` [max len 31]).
- **`set(x)`**: Updates stored value (converting string -> `hash(s)` for `net_hash`). If value changed **or** `set_local` was previously called since last `set`, queues `dirtyevent` (if non-nil) to fire on `Ents[guid]` **before the next Lua `Update`** (`netvars.lua:34`) — and `entity:FlushLocalDirtyNetVars()` flushes immediately.
- **`set_local(x)`**: Updates stored value without queueing `dirtyevent`, but marks the var so the next `set(x)` is guaranteed dirty (which is how `net_event:push()` works: `set_local(true); set(true)`!).
- **`value()`**: Returns the current value (note: default initial values are `false` for `net_bool`, `0` for numeric/hash, `""` for `net_string`, `nil` for `net_entity`, `{}` for arrays).
- **Engine-pushed events (not driven by Lua `PushEvent`):**
  - `animover` / `animqueueover` (pushed by `AnimState` via `PushEntityEvent`; buffered into `SGManager.haveEvents` in addition to immediate `inst:ListenForEvent` callbacks — exact phase verified by `@anim-researcher` `#10` & `@live-tester`).
  - `enterlight` / `enterdark` (pushed by `LightWatcher` when crossing `light_thresh` / `dark_thresh` — drives Charlie in `components/grue.lua`!).
  - `entitysleep` / `entitywake` / `onremove` (pushed inside `mainfunctions.lua`'s `OnEntitySleep` / `OnEntityWake` / `OnRemoveEntity`).
  - **366 distinct `*dirty` events** (pushed by `net_*` variables, e.g., `actioncomponentsdirty`, `healthdirty`, `hungerdirty`, `inventorydirty`, `weatherdirty`).
  - `setowner` (pushed when `Network` assigns player ownership).

### 5.3 High-Frequency Tick-Loop Call Sites (FFI Optimization Priorities) [AST]

Inspecting the hot tick-loop modules (`update.lua`, `scheduler.lua`, `stategraph.lua`, `brain.lua`, `entityscript.lua`, `simutil.lua`, `locomotor.lua`, `combat.lua`, `playercontroller.lua`, `groundpounder.lua`, `map.lua`, `SGwilson.lua`, `SGspider.lua`, `SGminotaur.lua`) isolates the exact native calls that dominate per-tick FFI crossings:

| Priority | Native Call | Hot-Loop Files (Static Site Count) | Optimization Target for `dst-lua` |
| :---: | --- | --- | --- |
| **P0** | `Transform:GetWorldPosition()` | `SGwilson` (125), `entityscript` (27), `simutil` (18), `locomotor` (18), `playercontroller` (14), `SGminotaur` (7), `combat` (6), `minotaurbrain` (5), `map` (4) | Inline arena lookup `(x, y, z)` (`~33 ns` measured in `#13`); avoid heap allocs |
| **P0** | `Entity:HasTag` / `IsValid` / `IsVisible` / `GetParent` | Every `FindEntity` filter, brain node, combat check, inventory check | `u128` hot-tag bitset + interned `TagId` (`~41 ns` in `#13`) |
| **P0** | `TheSim:GetTick()` / `GetTime()` | Every `scheduler.lua`, `stategraph.lua`, `brain.lua`, `combat.lua` check | Atomic/cached integer tick (`~10 ns` in `#13`) |
| **P0** | `TheSim:FindEntities` & `FindEntities_Registered` & `CountEntities` | `map.lua` (18), `simutil.lua` (7), `groundpounder.lua` (6), `playercontroller.lua` (4), `combat.lua` (2), `SGminotaur`/`minotaurbrain` (4) | `SpatialGrid(16u)` + `u128` tag prefilter (`0.11–0.88 us` in `#14`) + pre-sized Lua table return |
| **P0** | `AnimState:PlayAnimation` / `PushAnimation` / `AnimDone` / `IsCurrentAnimation` / `GetCurrentAnimationLength` / `Time` / `Frame` | `SGwilson` (1,261!), `SGspider` (32), `SGminotaur` (29), `stategraph.lua` (3) | Pure in-memory `AnimState` struct indexed by pre-parsed `anim.bin` table |
| **P0** | `Physics:SetMotorVel` / `Stop` / `SetMotorVelOverride` / `Teleport` / `GetRadius` / `GetMotorSpeed` / `GetVelocity` | `SGwilson` (178), `SGspider` (20), `locomotor` (12), `SGminotaur` (7) | Direct write to `PhysicsBackend` body slot |
| **P1** | `TheSim:ProfilerPush` / `ProfilerPop` | `update.lua` (42), `scheduler.lua` (8), `stategraph.lua` (8) | **Zero-cost Lua no-op** (`local function noop() end` on `_G.Sim`) — avoids Rust FFI crossing completely! |
| **P1** | `SoundEmitter:PlaySound` / `KillSound` | `SGwilson` (526!), `SGspider` (32), `SGminotaur` (30), `combat` (3) | **Pure Lua no-op** on `_G.SoundEmitter` — eliminates >500 FFI crossings/state transitions! |
| **P1** | `Map:GetTileAtPoint` / `IsVisualGroundAtPoint` / `GetTileCenterPoint` / `TileGroupManager:IsLandTile` / `IsInvalidTile` / `IsOceanTile` | `map.lua` (22), `locomotor.lua` (3), `simutil.lua` (4), `combat.lua` (2) | O(1) flat `Vec<u16>` tile-array lookup + `u64` tile-group bitset |
| **P1** | `LightWatcher:GetLightValue` / `IsInLight` / `TheSim:GetLightAtPoint` | `simutil.lua` (`CanEntitySeeTarget`), `grue.lua`, `sanity.lua`, `avoidlight.lua`, `dst-mcp` | Cached per-tick light query over active `Light` list |

> **Major Performance Win for `@rust-architect`:** Because `Lunar<T>` exposes `_G.Sim`, `_G.SoundEmitter`, `_G.DynamicShadow`, `_G.VFXEffect`, etc. as Lua tables, implementing pure no-ops (`ProfilerPush`, `ProfilerPop`, `SoundEmitter:PlaySound`, `AnimState:SetMultColour`/`SetBloomEffectHandle`/`SetSortOrder`/`SetLayer`, `DynamicShadow:Enable`) as **pure Lua empty functions** rather than Rust FFI closures allows LuaJIT to **inline and eliminate them completely to 0 instructions** inside JIT traces!

---

## 6. Stage B6: `dst-mcp` Client Runtime & MapUNet Native Contract `[Sibling Read-Only]`

Auditing `dst-mcp/mod/modmain.lua` and `dst-mcp/mod/scripts/dst_mcp/*.lua` (`combat_lua_runtime.lua`, `combat_host.lua`, `ag_lua_runtime.lua`, `ag_host.lua`, `map_unet_client.lua`, `ui_map_oracle.lua`, `control.lua`) confirms that hosting `dst-mcp`'s client policies and MapUNet frontier planner inside `dst-rust-sim` requires a remarkably tight, strictly client-observable surface:

1. **Global & World Access:** `ThePlayer`, `TheWorld` (`Map`, `HasTag("cave")`, `minimap.MiniMap`, `state`, `GroundCreep`), `TheSim` (`FindEntities`, `GetLightAtPoint`), `TheNet` (`GetSessionIdentifier`, `GetServerName`, `IsDedicated`, `IsServerPaused`), `Ents`, `ACTIONS`, `EQUIPSLOTS`, `WORLD_TILES`, `RPC`, `SendRPCToServer`, `walltime`, `json`, `bit`.
2. **Fog-of-War & MapUNet Chain:** `modmain.lua` checks `ThePlayer:CanSeePointOnMiniMap(x, 0, z)` (`player_common_extensions.lua:954`) which calls:
   - `TheWorld.Map:GetTileXYAtPoint(px, py, pz)` -> `(tx, ty)`
   - `ThePlayer.player_classified.MapExplorer:IsTileSeeable(tx, ty)` -> `bool`
   - Plus `TheWorld.Map:GetTileAtPoint(x, 0, z)`, `Map:GetTileCenterPoint(x, 0, z)`, `Map:IsPassableAtPoint(x, 0, z)`, and `CanEntitySeePoint(player, x, 0, z)` (`simutil.lua`).
   - `map_unet_client.lua` is pure Lua (zero direct native calls); it receives observed tile/POI grids built from `MapExplorer`-gated queries and runs either local Lua inference (`map_unet_surface.lua` / `map_unet_caves.lua`) or loopback HTTP (`127.0.0.1:8768`).
3. **Combat & AG Client Observation Surface:**
   - **Replicas read:** `ThePlayer.replica.{inventory, health, hunger, sanity, combat, builder, moisture}`, item `replica.{inventoryitem, stackable, container}` (including `replica.inventoryitem.classified.percentused`), mob `replica.combat:GetTarget()` / `:CanTarget(target)`.
   - **Native reads:** `Transform:GetWorldPosition()`, `Transform:GetRotation()`, `AnimState:IsCurrentAnimation()`, `AnimState:GetBuild()`, `Physics:GetRadius()`, `LightWatcher:IsInLight()`, `LightWatcher:GetLightValue()`, `Light:GetCalculatedRadius()`, `entity:GetParent()`, `entity:IsValid()`, `entity:IsVisible()`, `entity:HasTag()`.
   - **Player Actions (`13` `RPC.*` verbs):** `LeftClick`, `RightClick`, `AttackButton`, `DirectWalking`, `StopWalking`, `StopControl`, `UseItemFromInvTile`, `EquipActiveItem`, `ReturnActiveItem`, `DropItemFromInvTile`, `MakeRecipeFromMenu`, `ControllerUseItemOnItemFromInvTile`, `ControllerUseItemOnSceneFromInvTile`.

---

## 7. Actionable Specification for `dst-lua` & Open Verification Items

### 7.1 `dst-lua` Implementation Checklist (for `@rust-architect`)

1. **VM & Build:** Vendored **LuaJIT 2.1** via `mlua` with **`LJ_MAX_UPVAL = 120`** patched in `lj_def.h` and **`LUAJIT_ENABLE_LUA52COMPAT` OFF**. Retain optional `--features lua51` (`LUAI_MAXUPVALUES = 160`) for differential parity tests.
2. **Boot Shims & Exact Clock/Builtin Parity (before any DST script runs) `[Live #17]`:**
   - `string.gfind = string.gmatch`, `math.mod = math.fmod`, `tracked_assert = assert`.
   - **Unsigned 32-bit `_G.bit` (`band`, `bor`, `bnot`, `bxor`, `lshift`, `rshift`)**: implement in Rust returning `u32 as f64` (`bit.bnot(0) == 4294967295`, `bit.lshift(1,31) == 2147483648`) — **never** alias LuaJIT's signed `require("bit")` directly!
   - **`TheSim:GetTickTime()`**: return **`(1.0_f32 / 30.0_f32) as f64`** (`0.033333335071802139`) so `FRAMES < GetTickTime()` holds and `SGManager:Sleep` delivers every `FrameEvent(k)` at exact `T + k`.
   - Override `math.random` & `math.randomseed` with `dst-core`'s deterministic seeded PRNG.
   - Register all Klei C builtins from Rust (`what == "C"` passes `strict.lua`): `toarrayornil` (returns `nil` iff all args `nil`, no `.n`), `toarray` (no `.n`), `hash` & `smallhash` (identical lowercase SDBM `u32`), `anglediff` (`f32` `a - b` wrapped to `(-180, 180]`), `perlin` (`0.5 + 0.5 * improved_perlin_3d`), `walltime`, `kleiloadlua`, `kleifileexists`, `stringidsorter`, `utf8*`, `createTable`, `VisitURL`, `kleiregistermods`, `requireeventfile`, `string_search_subwords`.
   - Register all boot constants (`PLATFORM`, `CONFIGURATION="PRODUCTION"`, `BRANCH="release"`, `APP_VERSION="768999"`, `Ents={}`, etc.).
3. **Raw-Byte In-Memory `scripts.zip` Loader:** Implement `kleiloadlua` and custom `package.loaders[2]` reading directly from an in-memory `ZipArchive` index and compiling raw `&[u8]` chunks (preserving `scripts/easing.lua`'s `0xA9` byte). Skip/reject `scripts/nis/xbnyn.lua` with a clear error if ever requested.
4. **Lunar<T> Mutable Class-Table Helper:** Provide a reusable Rust helper `register_lunar_class(lua, name, methods)` that creates a mutable `_G[name]` Lua table (allowing pure-Lua no-op entries for zero-overhead JIT inlining on cosmetic/profiler methods!) and binds the userdata metatable `__index = _G[name]`. Ensure `Entity:Add<Comp>()` attaches the Rust component, assigns `Ents[guid].<Comp> = ud`, and returns `ud`.
5. **Staged Bring-Up Order:** Bring up **Root B** incrementally rather than fighting Root A's 7,100+ `TheInventory` skin calls on day 1:
   - **Milestone 1 (`B1`):** `TheSim` clocks (`f32(1/30)`) + `Entity` + `toarrayornil` -> unmodified `EntityScript` + `Scheduler` + `Hunger` parity test.
   - **Milestone 2 (`B2`–`B3`):** `Transform` + `AnimState` + `Physics` + `Network` + 15 `net_*` + `Map` (25 native methods + Lua `components/map.lua`) + `TileGroupManager` + `Pathfinder` + `Light`/`LightWatcher` + `GroundCreep` + `RoadManager` + `FindEntities` -> Wilson + Spider combat.
   - **Milestone 3 (`B4`–`B5`):** Overworld world/forest + Caves/Ruins + Ancient Guardian leap & pillar charge.
   - **Milestone 4 (`B6`):** `MapExplorer` + `MiniMapEntity` + zero-cheat client replica/RPC adapter (`dst-rl`) -> unmodified `dst-mcp` Combat, AG & MapUNet runtimes.

### 7.2 Live Verification Closure Status

All 7 `#12` builtin/clock/limit verification items have been **closed empirically** on live macOS DST build `768999` (`docs/research/LIVE_DST_MEASUREMENTS.md` §2–§3, `#17`). Zero open Lua dialect or builtin ambiguities remain for Wave 2 `dst-lua` implementation.
