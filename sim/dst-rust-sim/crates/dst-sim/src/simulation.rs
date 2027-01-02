//! Core `Simulation` runtime implementing the exact live-verified 11-step 30 Hz DST tick pipeline
//! (`docs/research/LIVE_DST_MEASUREMENTS.md` §3, `docs/research/ARCHITECTURE_SPEC.md` §5.6).

use crate::bootstrap::boot_world_runtime;
use crate::config::{PhysicsBackendKind, SimConfig, SimPopulationMode, WorldInput};
use crate::error::SimError;
pub use crate::replay_bridge::FrameReplayExtras;
use crate::replay_bridge::{build_static_world, capture_frame, classify_event_kind, shard_to_replay};
use crate::rpc::{RpcHandlers, SimRpc, SimRpcQueue};
use dst_anim::AnimCatalog;
use dst_core::{
    Guid, Vec3, PLAYER_REVEAL_RADIUS, SLEEP_RADIUS_SQ, TICK_DT_F32, WAKE_RADIUS_SQ,
};
use dst_lua::{ClientUserRecord, DstLuaHost, HostState, ScriptsArchive};
use dst_physics::{ContactEvent, FastDstPhysics, PhysicsBackend};
use dst_replay::{EventKind, ReplayEvent, ReplayFrame, ReplayMetadata, ReplayWriter, TileDelta};
use dst_world::{
    load_dst_save, load_world, GroundCreep, HydratedEntity, LoadedWorld, PopulationMode,
    RoadManager, ShardKind, TopologyGraph, WorldMap, WorldSource,
};
use mlua::{Function, Table};
use std::cell::RefCell;
use std::sync::Arc;

/// Curated set of headless-verified DST gameplay prefabs hydrated via full `SpawnPrefab`
/// when inside the active radius of a loaded save/map/arena.
fn is_full_hydration_prefab(prefab: &str) -> bool {
    matches!(
        prefab,
        "evergreen"
            | "evergreen_short"
            | "evergreen_normal"
            | "evergreen_tall"
            | "evergreen_sparse"
            | "pillar_ruins"
            | "pillar_cave"
            | "pillar_cave_rock"
            | "pillar_algae"
            | "pillar_stalactite"
            | "minotaur"
            | "log"
            | "axe"
            | "armorwood"
            | "lantern"
            | "twigs"
            | "cutgrass"
            | "flint"
            | "rocks"
            | "goldnugget"
            | "silk"
            | "spidergland"
            | "pinecone"
            | "beefalo"
            | "tallbird"
            | "hound"
            | "firehound"
            | "icehound"
            | "pigman"
            | "killerbee"
            | "lightninggoat"
            | "frog"
            | "bee"
            | "butterfly"
            | "otter"
            | "catcoon"
            | "merm"
            | "crawlinghorror"
            | "terrorbeak"
            | "crawlingnightmare"
            | "nightmarebeak"
            | "ruinsnightmare"
            | "rook"
            | "bishop"
            | "knight"
            | "rook_nightmare"
            | "bishop_nightmare"
            | "knight_nightmare"
            | "slurper"
            | "worm"
            | "monkey"
            | "bunnyman"
            | "tentacle"
            | "bigshadowtentacle"
            | "bat"
            | "slurtle"
            | "snurtle"
            | "mushgnome"
            | "molebat"
            | "spider"
            | "spider_warrior"
            | "spider_hider"
            | "spider_spitter"
            | "spider_dropper"
            | "dropperweb"
            | "spiderhole"
            | "spiderden"
            | "spiderden_2"
            | "spiderden_3"
            | "spidereggsack"
            | "molehat"
            | "minerhat"
            | "yellowamulet"
            | "hambat"
            | "ruins_bat"
            | "footballhat"
            | "panflute"
            | "torch"
            | "armormarble"
            | "backpack"
            | "cane"
            | "spear"
            | "tentaclespike"
            | "slurtlehat"
            | "ruinshat"
            | "eyebrellahat"
            | "pickaxe"
            | "perogies"
            | "blue_cap"
            | "green_cap"
            | "red_cap"
            | "trailmix"
            | "butterflymuffin"
            | "healingsalve"
            | "berries"
            | "butterflywings"
            | "meat"
            | "smallmeat"
            | "lightbulb"
            | "carrot"
            | "monstermeat"
            | "pigskin"
            | "berrybush"
            | "berrybush2"
            | "berrybush_juicy"
            | "rock1"
            | "rock2"
            | "rock_flintless"
            | "campfire"
            | "firepit"
            | "pighouse"
            | "grass"
            | "sapling"
            | "rabbithouse"
            | "minotaurchest"
            | "flower_cave"
            | "flower_cave_double"
            | "flower_cave_triple"
            | "flower_cave_withered"
            | "flower_cave_double_withered"
            | "flower_cave_triple_withered"
            | "fissure"
            | "fissure_lower"
            | "nightmarelight"
            | "cave_fern"
            // Phase 1 Tier 0-5 realistic survival clutter, foods, tools, hats & caller staffs
            | "shovel"
            | "hammer"
            | "razor"
            | "charcoal"
            | "nitre"
            | "rope"
            | "boards"
            | "cutstone"
            | "nightmarefuel"
            | "thulecite"
            | "thulecite_pieces"
            | "gears"
            | "redgem"
            | "bluegem"
            | "purplegem"
            | "orangegem"
            | "yellowgem"
            | "greengem"
            | "cookedmeat"
            | "meat_dried"
            | "smallmeat_dried"
            | "monstermeat_dried"
            | "honeyham"
            | "bonestew"
            | "meatballs"
            | "cookedmonstermeat"
            | "berries_cooked"
            | "carrot_cooked"
            | "blue_cap_cooked"
            | "green_cap_cooked"
            | "red_cap_cooked"
            | "cave_banana"
            | "cave_banana_cooked"
            | "wormlight"
            | "wormlight_lesser"
            | "livinglog"
            | "cutlichen"
            | "bandage"
            | "piggyback"
            | "heatrock"
            | "umbrella"
            | "strawhat"
            | "tophat"
            | "winterhat"
            | "sewing_kit"
            | "seeds"
            | "petals"
            | "beefalowool"
            | "stinger"
            | "houndstooth"
            | "ash"
            | "poop"
            | "guano"
            | "foliage"
            | "batwing"
            | "slurtleslime"
            | "slurper_pelt"
            | "yellowstaff"
            | "opalstaff"
            | "stafflight"
            | "staffcoldlight"
    )
}

/// Synthetic (clip, facing mask, frame rate, frame count) for offline simulation tests.
pub type FixtureClip = (&'static str, u8, f32, u32);

/// Shared archive-only fixtures for the active roster. Real animation catalogs never
/// load these banks, so missing clips in a supplied Steam data directory still fail.
pub const ROSTER_ANIM_BANKS: &[(&str, &[FixtureClip])] = &[
    ("spear", &[("idle", 0xff, 30.0, 2)]),
    ("ham_bat", &[("idle", 0xff, 30.0, 2)]),
    ("armor_wood", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
    ("footballhat", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
    ("molehat", &[("anim", 0xff, 30.0, 2), ("idle", 0xff, 30.0, 2)]),
    (
        "spider_cocoon",
        &[
            ("grow_sac_to_small", 0xff, 30.0, 14),
            ("grow_small_to_medium", 0xff, 30.0, 21),
            ("grow_medium_to_large", 0xff, 30.0, 21),
            ("grow_small_to_med", 0xff, 30.0, 21),
            ("grow_med_to_large", 0xff, 30.0, 21),
            ("cocoon_small", 0xff, 30.0, 1),
            ("cocoon_medium", 0xff, 30.0, 1),
            ("cocoon_large", 0xff, 30.0, 1),
            ("cocoon_small_hit", 0xff, 30.0, 16),
            ("cocoon_medium_hit", 0xff, 30.0, 17),
            ("cocoon_large_hit", 0xff, 30.0, 21),
            ("cocoon_small_hit_combat", 0xff, 30.0, 17),
            ("cocoon_medium_hit_combat", 0xff, 30.0, 21),
            ("cocoon_large_hit_combat", 0xff, 30.0, 23),
            ("cocoon_enter", 0xff, 30.0, 17),
            ("cocoon_sleep_loop", 0xff, 30.0, 77),
            ("cocoon_dead", 0xff, 30.0, 4),
        ],
    ),
    ("spider_egg_sac", &[("idle", 0xff, 30.0, 1)]),
    (
        "campfire_fire",
        &[
            ("level1", 0xff, 30.0, 12),
            ("level2", 0xff, 30.0, 12),
            ("level3", 0xff, 30.0, 12),
            ("level4", 0xff, 30.0, 12),
        ],
    ),
    (
        "ferns",
        &[
            ("f1", 0xff, 30.0, 4),
            ("f2", 0xff, 30.0, 4),
            ("f3", 0xff, 30.0, 4),
            ("f4", 0xff, 30.0, 4),
            ("f5", 0xff, 30.0, 4),
            ("f6", 0xff, 30.0, 4),
            ("f7", 0xff, 30.0, 4),
            ("f8", 0xff, 30.0, 4),
            ("f9", 0xff, 30.0, 4),
            ("f10", 0xff, 30.0, 4),
        ],
    ),
    ("torch", &[("idle", 0xff, 30.0, 2), ("spin_loop", 0xff, 30.0, 12), ("land", 0xff, 30.0, 10)]),
    ("guano", &[("dump", 0xff, 30.0, 12), ("idle", 0xff, 30.0, 2)]),
    ("flies", &[("swarm_pre", 0xff, 30.0, 10), ("swarm_loop", 0xff, 30.0, 20), ("swarm_pst", 0xff, 30.0, 10)]),
    ("bulb", &[("idle", 0xff, 30.0, 4)]),
    ("pickaxe", &[("idle", 0xff, 30.0, 2)]),
    ("campfire", &[("idle", 0xff, 30.0, 4), ("dead", 0xff, 30.0, 2)]),
    ("grass", &[("idle", 0xff, 30.0, 30), ("picked", 0xff, 30.0, 4)]),
    ("sapling", &[("sway", 0xff, 30.0, 30), ("empty", 0xff, 30.0, 4)]),
    ("rock", &[("full", 0xff, 30.0, 4), ("med", 0xff, 30.0, 4), ("low", 0xff, 30.0, 4), ("f1", 0xff, 30.0, 4), ("f2", 0xff, 30.0, 4), ("f3", 0xff, 30.0, 4), ("idle", 0xff, 30.0, 4)]),
    ("pig_house", &[("idle", 0xff, 30.0, 4), ("lit", 0xff, 30.0, 4)]),
    ("pig_king", &[("idle", 0xff, 30.0, 40), ("sleep_loop", 0xff, 30.0, 40)]),
    ("shadowcreature1", &[("appear", 0xff, 30.0, 12), ("idle_loop", 0xff, 30.0, 47)]),
    ("shadowcreature2", &[("appear", 0xff, 30.0, 15), ("idle_loop", 0xff, 30.0, 42)]),
    ("shadowcreature3", &[("appear", 0xff, 30.0, 15), ("idle_loop", 0xff, 30.0, 43), ("taunt", 0xff, 30.0, 46), ("walk_pre", 0xff, 30.0, 6), ("walk_loop", 0xff, 30.0, 20), ("walk_pst", 0xff, 30.0, 6), ("atk_pre", 0xff, 30.0, 12), ("atk", 0xff, 30.0, 18), ("hit", 0xff, 30.0, 8), ("disappear", 0xff, 30.0, 14), ("death", 0xff, 30.0, 14)]),
    ("beefalo", &[("idle_loop", 0xff, 30.0, 72)]),
    ("tallbird", &[("sleep_pst", 0xff, 30.0, 46)]),
    ("bishop", &[("idle_loop", 0xff, 30.0, 34)]),
    ("knight", &[("idle_loop", 0xff, 30.0, 34)]),
    ("slurper", &[("idle_loop", 0xff, 30.0, 20), ("taunt", 0xff, 30.0, 20), ("roll_pre", 0xff, 30.0, 8), ("roll_loop", 0xff, 30.0, 16), ("roll_pst", 0xff, 30.0, 8), ("headslurp", 0xff, 30.0, 16), ("headslurpmiss", 0xff, 30.0, 16)]),
    ("slurtle", &[("idle", 0xff, 30.0, 59), ("taunt", 0xff, 30.0, 20), ("hide", 0xff, 30.0, 12), ("hide_loop", 0xff, 30.0, 20), ("emerge", 0xff, 30.0, 12)]),
    ("slurtle_slime", &[("idle", 0xff, 30.0, 4)]),
    ("slurtle_shellpieces", &[("idle", 0xff, 30.0, 4)]),
    (
        "fire_large_character",
        &[
            ("pre_small", 0xff, 30.0, 8),
            ("loop_small", 0xff, 30.0, 12),
            ("post_small", 0xff, 30.0, 8),
            ("post_small_fast", 0xff, 30.0, 4),
            ("pre_med", 0xff, 30.0, 8),
            ("loop_med", 0xff, 30.0, 12),
            ("post_med", 0xff, 30.0, 8),
            ("post_med_fast", 0xff, 30.0, 4),
            ("pre_large", 0xff, 30.0, 8),
            ("loop_large", 0xff, 30.0, 12),
            ("post_large", 0xff, 30.0, 8),
            ("post_large_fast", 0xff, 30.0, 4),
            ("loop_fire_flicker", 0xff, 30.0, 12),
        ],
    ),
    (
        "fire",
        &[
            ("level1", 0xff, 30.0, 12),
            ("level2", 0xff, 30.0, 12),
            ("level3", 0xff, 30.0, 12),
            ("level4", 0xff, 30.0, 12),
        ],
    ),
    ("smoke_out", &[("smoke_loop", 0xff, 30.0, 12)]),
    ("worm", &[("mound_idle", 0xff, 30.0, 3), ("mound", 0xff, 30.0, 12), ("mound_out", 0xff, 30.0, 14), ("idle_loop", 0xff, 30.0, 20), ("walk_pre", 0xff, 30.0, 6), ("walk_loop", 0xff, 30.0, 16), ("walk_pst", 0xff, 30.0, 6), ("atk_pre", 0xff, 30.0, 10), ("atk", 0xff, 30.0, 18), ("taunt", 0xff, 30.0, 18), ("eat", 0xff, 30.0, 14), ("pickup", 0xff, 30.0, 12), ("lure_enter", 0xff, 30.0, 12), ("lure_exit", 0xff, 30.0, 12), ("hit", 0xff, 30.0, 8), ("death", 0xff, 30.0, 18)]),
    ("kiki", &[("idle_loop", 0xff, 30.0, 18), ("taunt", 0xff, 30.0, 20), ("throw", 0xff, 30.0, 18), ("eat", 0xff, 30.0, 14), ("interact", 0xff, 30.0, 14)]),
    ("manrabbit", &[("idle_loop", 0xff, 30.0, 16), ("idle_creepy", 0xff, 30.0, 54), ("idle_angry", 0xff, 30.0, 24), ("idle_happy", 0xff, 30.0, 24), ("abandon", 0xff, 30.0, 16), ("hungry", 0xff, 30.0, 16), ("eat", 0xff, 30.0, 16)]),
    ("tentacle", &[("idle", 0xff, 30.0, 1), ("breach_pre", 0xff, 30.0, 12), ("breach_loop", 0xff, 30.0, 16), ("breach_pst", 0xff, 30.0, 10), ("atk_pre", 0xff, 30.0, 10), ("atk_loop", 0xff, 30.0, 18), ("atk_pst", 0xff, 30.0, 10), ("atk_idle", 0xff, 30.0, 12), ("ground_pre", 0xff, 30.0, 10), ("ground_loop", 0xff, 30.0, 16), ("ground_pst", 0xff, 30.0, 10), ("hit", 0xff, 30.0, 8), ("death", 0xff, 30.0, 18)]),
    ("tentacle_arm", &[("idle", 0xff, 30.0, 1), ("breach_pre", 0xff, 30.0, 18), ("breach_loop", 0xff, 30.0, 21)]),
    ("spider_mound", &[("full", 0xff, 30.0, 5)]),
    ("spider_hider", &[("cower", 0xff, 30.0, 3), ("cower_loop", 0xff, 30.0, 30)]),
    ("spider_spitter", &[("cower", 0xff, 30.0, 3), ("cower_loop", 0xff, 30.0, 30), ("spit", 0xff, 30.0, 16), ("taunt", 0xff, 30.0, 18), ("walk_pre", 0xff, 30.0, 6), ("walk_loop", 0xff, 30.0, 16), ("walk_pst", 0xff, 30.0, 6), ("atk", 0xff, 30.0, 18), ("hit", 0xff, 30.0, 8), ("death", 0xff, 30.0, 18), ("idle", 0xff, 30.0, 18)]),
    (
        "hound",
        &[
            ("taunt", 0xff, 30.0, 39),
            ("howl", 0xff, 30.0, 23),
            ("eat_pre", 0xff, 30.0, 23),
            ("eat_loop", 0xff, 30.0, 16),
            ("eat_pst", 0xff, 30.0, 12),
            ("scared_pre", 0xff, 30.0, 9),
            ("scared_loop", 0xff, 30.0, 12),
            ("scared_pst", 0xff, 30.0, 4),
        ],
    ),
    (
        "fire_large_character",
        &[
            ("pre_small", 0xff, 30.0, 48),
            ("loop_small", 0xff, 30.0, 59),
            ("post_small", 0xff, 30.0, 49),
            ("post_small_fast", 0xff, 30.0, 16),
            ("pre_med", 0xff, 30.0, 48),
            ("loop_med", 0xff, 30.0, 59),
            ("post_med", 0xff, 30.0, 49),
            ("post_med_fast", 0xff, 30.0, 16),
            ("pre_large", 0xff, 30.0, 48),
            ("loop_large", 0xff, 30.0, 59),
            ("post_large", 0xff, 30.0, 49),
            ("post_large_fast", 0xff, 30.0, 16),
            ("loop_fire_flicker", 0xff, 30.0, 39),
        ],
    ),
    ("meat", &[("raw", 0xff, 30.0, 4), ("cooked", 0xff, 30.0, 4)]),
    ("meat_small", &[("raw", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("monstermeat", &[("idle", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("frog_legs", &[("idle", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("ashes", &[("idle", 0xff, 30.0, 1), ("disappear", 0xff, 30.0, 50), ("eaten", 0xff, 30.0, 15)]),
    ("batwing", &[("raw", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("batnose", &[("raw", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("fishmeat", &[("raw", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("fishmeat_small", &[("raw", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("kelp", &[("idle", 0xff, 30.0, 1), ("cooked", 0xff, 30.0, 1)]),
    ("drumstick", &[("raw", 0xff, 30.0, 2), ("cooked", 0xff, 30.0, 2)]),
    ("carrot", &[("idle", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("berries", &[("idle", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("berries_juicy", &[("idle", 0xff, 30.0, 3), ("cooked", 0xff, 30.0, 3)]),
    ("egg", &[("egg", 0xff, 30.0, 2), ("cooked", 0xff, 30.0, 2)]),
    ("moon_cap", &[("moon_cap", 0xff, 30.0, 3), ("moon_cap_cooked", 0xff, 30.0, 3)]),
    (
        "spore_moon",
        &[
            ("idle_flight_loop", 0xff, 30.0, 72),
            ("pre_cough_out", 0xff, 30.0, 29),
            ("cough_out", 0xff, 30.0, 50),
            ("rumble", 0xff, 30.0, 18),
            ("explode", 0xff, 30.0, 24),
        ],
    ),
    (
        "sporecloud",
        &[
            ("sporecloud_pre", 0xff, 30.0, 12),
            ("sporecloud_loop", 0xff, 30.0, 24),
            ("sporecloud_pst", 0xff, 30.0, 12),
            ("sporecloud_overlay_pre", 0xff, 30.0, 12),
            ("sporecloud_overlay_loop", 0xff, 30.0, 24),
            ("sporecloud_overlay_pst", 0xff, 30.0, 12),
        ],
    ),
    (
        "sporecloud_base",
        &[
            ("sporecloud_base_pre", 0xff, 30.0, 12),
            ("sporecloud_base_idle", 0xff, 30.0, 24),
            ("sporecloud_base_pst", 0xff, 30.0, 12),
        ],
    ),
    ("livinglog", &[("idle", 0xff, 30.0, 4)]),
    ("mushrooms", &[("red_cap_cooked", 0xff, 30.0, 3), ("blue_cap_cooked", 0xff, 30.0, 3), ("green_cap_cooked", 0xff, 30.0, 3)]),
    ("cave_banana", &[("idle", 0xff, 30.0, 4), ("cooked", 0xff, 30.0, 4)]),
    ("worm_light", &[("idle", 0xff, 30.0, 4)]),
    ("worm_light_lesser", &[("idle", 0xff, 30.0, 4)]),
    ("slurper_pelt", &[("idle", 0xff, 30.0, 4)]),
    ("manrabbit_tail", &[("idle", 0xff, 30.0, 4)]),
    ("coontail", &[("idle", 0xff, 30.0, 1)]),
    ("lightning_goat_horn", &[("idle", 0xff, 30.0, 2)]),
    ("beefalo_wool", &[("idle", 0xff, 30.0, 1)]),
    (
        "pigman",
        &[
            ("idle_loop", 0xff, 30.0, 16),
            ("idle_creepy", 0xff, 30.0, 54),
            ("idle_angry", 0xff, 30.0, 24),
            ("idle_happy", 0xff, 30.0, 24),
            ("idle_scared", 0xff, 30.0, 24),
            ("abandon", 0xff, 30.0, 16),
            ("hungry", 0xff, 30.0, 16),
            ("eat", 0xff, 30.0, 16),
            ("buff", 0xff, 30.0, 16),
            ("win", 0xff, 30.0, 16),
            ("pig_pickup", 0xff, 30.0, 12),
            ("pig_take", 0xff, 30.0, 12),
            ("transform_pig_were", 0xff, 30.0, 20),
            ("transform_were_pig", 0xff, 30.0, 20),
            ("were_idle_loop", 0xff, 30.0, 24),
            ("were_walk_pre", 0xff, 30.0, 6),
            ("were_walk_loop", 0xff, 30.0, 16),
            ("were_walk_pst", 0xff, 30.0, 6),
            ("were_run_pre", 0xff, 30.0, 6),
            ("were_run_loop", 0xff, 30.0, 12),
            ("were_run_pst", 0xff, 30.0, 6),
            ("were_atk_pre", 0xff, 30.0, 6),
            ("were_atk", 0xff, 30.0, 16),
            ("were_atk_pst", 0xff, 30.0, 8),
            ("were_hit", 0xff, 30.0, 8),
            ("howl", 0xff, 30.0, 30),
            ("death", 0xff, 30.0, 18),
        ],
    ),
    ("bat", &[("fly_loop", 0xff, 30.0, 20), ("atk", 0xff, 30.0, 16), ("taunt", 0xff, 30.0, 16), ("eat", 0xff, 30.0, 14), ("hit", 0xff, 30.0, 8), ("death", 0xff, 30.0, 18)]),
    ("bee", &[("idle", 0xff, 30.0, 3), ("idle_angry", 0xff, 30.0, 4), ("walk_pre", 0xff, 30.0, 4), ("walk_loop", 0xff, 30.0, 12), ("take_off", 0xff, 30.0, 8), ("land", 0xff, 30.0, 8), ("land_idle", 0xff, 30.0, 8), ("atk", 0xff, 30.0, 14), ("hit", 0xff, 30.0, 8), ("death", 0xff, 30.0, 14)]),
    (
        "lightning_goat",
        &[
            ("idle_loop", 0xff, 30.0, 44),
            ("taunt_pre", 0xff, 30.0, 12),
            ("taunt", 0xff, 30.0, 78),
            ("taunt_pst", 0xff, 30.0, 12),
            ("bleet", 0xff, 30.0, 40),
            ("shock", 0xff, 30.0, 18),
            ("shock_pst", 0xff, 30.0, 14),
            ("trans", 0xff, 30.0, 44),
            ("sleep_pre", 0xff, 30.0, 79),
            ("sleep_loop", 0xff, 30.0, 56),
            ("sleep_pst", 0xff, 30.0, 56),
            ("death_2", 0xff, 30.0, 43),
        ],
    ),
    ("frog", &[("idle", 0xff, 30.0, 89), ("jump_pre", 0xff, 30.0, 6), ("jump", 0xff, 30.0, 12), ("jump_pst", 0xff, 30.0, 6), ("atk_pre", 0xff, 30.0, 8), ("atk", 0xff, 30.0, 16), ("hit", 0xff, 30.0, 8), ("death", 0xff, 30.0, 16)]),
    ("butterfly", &[("idle", 0xff, 30.0, 12), ("take_off", 0xff, 30.0, 16), ("flight_cycle", 0xff, 30.0, 20), ("idle_flight_loop", 0xff, 30.0, 44), ("land", 0xff, 30.0, 12), ("death", 0xff, 30.0, 12)]),
    ("minerhat", &[("anim", 0xff, 30.0, 1)]),
    ("eyebrellahat", &[("anim", 0xff, 30.0, 1)]),
    ("slurtlehat", &[("anim", 0xff, 30.0, 1)]),
    ("ruinshat", &[("anim", 0xff, 30.0, 1)]),
    ("amulets", &[("yellowamulet", 0xff, 30.0, 2)]),
    ("armor_marble", &[("anim", 0xff, 30.0, 1)]),
    ("backpack1", &[("anim", 0xff, 30.0, 1), ("swap14", 0xff, 30.0, 1)]),
    ("statue_ruins_fx", &[("transform_nightmare", 0xff, 30.0, 27)]),
    ("cane", &[("idle", 0xff, 30.0, 1)]),
    ("pan_flute", &[("idle", 0xff, 30.0, 1)]),
    ("spike", &[("idle", 0xff, 30.0, 45)]),
    ("spider_gland_salve", &[("idle", 0xff, 30.0, 4)]),
    ("cook_pot_food", &[("idle", 0xff, 30.0, 1)]),
    ("mushrooms", &[("blue_cap", 0xff, 30.0, 3), ("green_cap", 0xff, 30.0, 3), ("red_cap", 0xff, 30.0, 3)]),
    ("butterfly_wings", &[("idle", 0xff, 30.0, 1)]),
    ("berries", &[("idle", 0xff, 30.0, 3)]),
    ("meat", &[("raw", 0xff, 30.0, 4)]),
    ("meat_small", &[("raw", 0xff, 30.0, 3)]),
    ("pigskin", &[("idle", 0xff, 30.0, 4)]),
    ("berrybush", &[("idle", 0xff, 30.0, 1)]),
    ("berrybush2", &[("idle", 0xff, 30.0, 69)]),
    ("berrybush_juicy", &[("idle", 0xff, 30.0, 79)]),
    ("firepit", &[("idle", 0xff, 30.0, 1)]),
    ("rock2", &[("full", 0xff, 30.0, 6)]),
    ("rock_flintless", &[("full", 0xff, 30.0, 6)]),
    ("pandoras_chest_large", &[("closed", 0xff, 30.0, 2)]),
    ("rabbithouse", &[("idle", 0xff, 30.0, 2)]),
    ("bulb_plant_single", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 19), ("idle", 0xff, 30.0, 12), ("picked", 0xff, 30.0, 2), ("picking", 0xff, 30.0, 8), ("idle_dead", 0xff, 30.0, 2), ("grow", 0xff, 30.0, 12)]),
    ("bulb_plant_double", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 20), ("idle", 0xff, 30.0, 12), ("picked", 0xff, 30.0, 2), ("picking", 0xff, 30.0, 8), ("idle_dead", 0xff, 30.0, 2), ("grow", 0xff, 30.0, 12)]),
    ("bulb_plant_triple", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 20), ("idle", 0xff, 30.0, 12), ("picked", 0xff, 30.0, 2), ("picking", 0xff, 30.0, 8), ("idle_dead", 0xff, 30.0, 2), ("grow", 0xff, 30.0, 12)]),
    ("bulb_plant_springy", &[("off", 0xff, 30.0, 1), ("recharge", 0xff, 30.0, 20), ("idle", 0xff, 30.0, 12), ("picked", 0xff, 30.0, 2), ("picking", 0xff, 30.0, 8), ("idle_dead", 0xff, 30.0, 2), ("grow", 0xff, 30.0, 12)]),
    (
        "otter_basics",
        &[
            ("idle", 0xff, 30.0, 24),
            ("idle_loop", 0xff, 30.0, 24),
            ("walk_pre", 0xff, 30.0, 6),
            ("walk_loop", 0xff, 30.0, 16),
            ("walk_pst", 0xff, 30.0, 6),
            ("run_pre", 0xff, 30.0, 6),
            ("run_loop", 0xff, 30.0, 12),
            ("run_pst", 0xff, 30.0, 6),
            ("taunt", 0xff, 30.0, 18),
            ("attack", 0xff, 30.0, 18),
            ("bite", 0xff, 30.0, 18),
            ("pickup", 0xff, 30.0, 12),
            ("drop", 0xff, 30.0, 12),
            ("eat_pre", 0xff, 30.0, 10),
            ("eat_none", 0xff, 30.0, 10),
            ("eat_pst", 0xff, 30.0, 8),
            ("sleep_pre", 0xff, 30.0, 12),
            ("sleep_loop", 0xff, 30.0, 24),
            ("sleep_pst", 0xff, 30.0, 12),
            ("frozen", 0xff, 30.0, 12),
            ("frozen_loop_pst", 0xff, 30.0, 12),
            ("hit", 0xff, 30.0, 8),
            ("death", 0xff, 30.0, 18),
            ("death_idle", 0xff, 30.0, 12),
        ],
    ),
    (
        "catcoon",
        &[
            ("idle", 0xff, 30.0, 24),
            ("idle_loop", 0xff, 30.0, 24),
            ("walk_pre", 0xff, 30.0, 6),
            ("walK_pre", 0xff, 30.0, 6),
            ("walk_loop", 0xff, 30.0, 16),
            ("walk_pst", 0xff, 30.0, 6),
            ("taunt_pre", 0xff, 30.0, 8),
            ("taunt", 0xff, 30.0, 16),
            ("taunt_pst", 0xff, 30.0, 8),
            ("jump_atk", 0xff, 30.0, 20),
            ("jump_grab", 0xff, 30.0, 18),
            ("action", 0xff, 30.0, 14),
            ("furball_pre_loop", 0xff, 30.0, 12),
            ("furball", 0xff, 30.0, 16),
            ("sleep_pre", 0xff, 30.0, 12),
            ("sleep_loop", 0xff, 30.0, 24),
            ("sleep_pst", 0xff, 30.0, 12),
            ("frozen", 0xff, 30.0, 12),
            ("frozen_loop_pst", 0xff, 30.0, 12),
            ("atk", 0xff, 30.0, 16),
            ("hit", 0xff, 30.0, 8),
            ("death", 0xff, 30.0, 18),
        ],
    ),
    (
        "grotto_mushgnome",
        &[
            ("idle_loop", 0xff, 30.0, 30),
            ("tree_idle", 0xff, 30.0, 30),
            ("walk_pre", 0xff, 30.0, 6),
            ("walk_loop", 0xff, 30.0, 20),
            ("walk_pst", 0xff, 30.0, 6),
            ("atk_pre", 0xff, 30.0, 10),
            ("atk_loop", 0xff, 30.0, 20),
            ("atk_pst", 0xff, 30.0, 10),
            ("panic_pre", 0xff, 30.0, 8),
            ("panic_loop", 0xff, 30.0, 16),
            ("sleep_pre", 0xff, 30.0, 12),
            ("sleep_loop", 0xff, 30.0, 24),
            ("sleep_pst", 0xff, 30.0, 12),
            ("frozen", 0xff, 30.0, 12),
            ("frozen_loop_pst", 0xff, 30.0, 12),
            ("spawn", 0xff, 30.0, 16),
            ("taunt", 0xff, 30.0, 20),
            ("hit", 0xff, 30.0, 8),
            ("death", 0xff, 30.0, 20),
        ],
    ),
    (
        "molebat",
        &[
            ("idle", 0xff, 30.0, 24),
            ("idle_loop", 0xff, 30.0, 24),
            ("idle_sit", 0xff, 30.0, 24),
            ("idle_smell", 0xff, 30.0, 24),
            ("walk_pre", 0xff, 30.0, 6),
            ("walk_loop", 0xff, 30.0, 16),
            ("walk_pst", 0xff, 30.0, 6),
            ("ally_call", 0xff, 30.0, 18),
            ("eat", 0xff, 30.0, 14),
            ("spawn", 0xff, 30.0, 14),
            ("suck_in", 0xff, 30.0, 16),
            ("taunt", 0xff, 30.0, 20),
            ("attack", 0xff, 30.0, 16),
            ("atk", 0xff, 30.0, 16),
            ("sleep_pre", 0xff, 30.0, 12),
            ("sleep_loop", 0xff, 30.0, 24),
            ("sleep_pst", 0xff, 30.0, 12),
            ("frozen", 0xff, 30.0, 12),
            ("frozen_loop_pst", 0xff, 30.0, 12),
            ("hit", 0xff, 30.0, 8),
            ("death", 0xff, 30.0, 18),
        ],
    ),
    ("ruins_bat", &[("idle", 0xff, 30.0, 2)]),
    ("nightmare_crack_upper", &[("idle_closed", 0xff, 30.0, 2), ("open_1", 0xff, 30.0, 12), ("open_2", 0xff, 30.0, 12), ("idle_open", 0xff, 30.0, 12), ("idle_open_rift", 0xff, 30.0, 12), ("close_1", 0xff, 30.0, 12), ("close_2", 0xff, 30.0, 12)]),
    ("nightmare_crack_ruins", &[("idle_closed", 0xff, 30.0, 2), ("open_1", 0xff, 30.0, 12), ("open_2", 0xff, 30.0, 12), ("idle_open", 0xff, 30.0, 12), ("idle_open_rift", 0xff, 30.0, 12), ("close_1", 0xff, 30.0, 12), ("close_2", 0xff, 30.0, 12)]),
    ("rock_light", &[("idle_closed", 0xff, 30.0, 2), ("open_1", 0xff, 30.0, 12), ("open_2", 0xff, 30.0, 12), ("idle_open", 0xff, 30.0, 12), ("close_1", 0xff, 30.0, 12), ("close_2", 0xff, 30.0, 12)]),
    ("rock_light_fx", &[("idle_closed", 0xff, 30.0, 2), ("open_1", 0xff, 30.0, 12), ("open_2", 0xff, 30.0, 12), ("idle_open", 0xff, 30.0, 12), ("close_1", 0xff, 30.0, 12), ("close_2", 0xff, 30.0, 12)]),
    ("nightmare_crack_upper_fx", &[("idle_closed", 0xff, 30.0, 2), ("open_1", 0xff, 30.0, 12), ("open_2", 0xff, 30.0, 12), ("idle_open", 0xff, 30.0, 12), ("close_1", 0xff, 30.0, 12), ("close_2", 0xff, 30.0, 12)]),
    ("nightmare_crack_ruins_fx", &[("idle_closed", 0xff, 30.0, 2), ("open_1", 0xff, 30.0, 12), ("open_2", 0xff, 30.0, 12), ("idle_open", 0xff, 30.0, 12), ("close_1", 0xff, 30.0, 12), ("close_2", 0xff, 30.0, 12)]),
    ("spore", &[("flight_cycle", 0xff, 30.0, 12)]),
    // Phase 1 Tier 0-5 clutter, foods, tools, hats & caller staffs
    ("shovel", &[("idle", 0xff, 30.0, 2)]),
    ("hammer", &[("idle", 0xff, 30.0, 2)]),
    ("razor", &[("idle", 0xff, 30.0, 2)]),
    ("charcoal", &[("idle", 0xff, 30.0, 2)]),
    ("nitre", &[("idle", 0xff, 30.0, 2)]),
    ("rope", &[("idle", 0xff, 30.0, 2)]),
    ("boards", &[("idle", 0xff, 30.0, 2)]),
    ("cutstone", &[("idle", 0xff, 30.0, 2)]),
    ("nightmarefuel", &[("idle_loop", 0xff, 30.0, 24)]),
    ("thulecite", &[("anim", 0xff, 30.0, 2)]),
    ("thulecite_pieces", &[("anim", 0xff, 30.0, 2)]),
    ("gears", &[("idle", 0xff, 30.0, 2)]),
    (
        "gems",
        &[
            ("redgem_idle", 0xff, 30.0, 2),
            ("redgem_sparkle", 0xff, 30.0, 12),
            ("bluegem_idle", 0xff, 30.0, 2),
            ("bluegem_sparkle", 0xff, 30.0, 12),
            ("purplegem_idle", 0xff, 30.0, 2),
            ("purplegem_sparkle", 0xff, 30.0, 12),
            ("orangegem_idle", 0xff, 30.0, 2),
            ("orangegem_sparkle", 0xff, 30.0, 12),
            ("yellowgem_idle", 0xff, 30.0, 2),
            ("yellowgem_sparkle", 0xff, 30.0, 12),
            ("greengem_idle", 0xff, 30.0, 2),
            ("greengem_sparkle", 0xff, 30.0, 12),
        ],
    ),
    (
        "meat_rack_food",
        &[
            ("idle_dried_large", 0xff, 30.0, 2),
            ("idle_dried_small", 0xff, 30.0, 2),
            ("idle_dried_monster", 0xff, 30.0, 2),
        ],
    ),
    ("algae", &[("idle", 0xff, 30.0, 2)]),
    ("bandage", &[("idle", 0xff, 30.0, 2)]),
    ("piggyback", &[("anim", 0xff, 30.0, 2)]),
    (
        "heat_rock",
        &[
            ("1", 0xff, 30.0, 2),
            ("2", 0xff, 30.0, 2),
            ("3", 0xff, 30.0, 2),
            ("4", 0xff, 30.0, 2),
            ("5", 0xff, 30.0, 2),
        ],
    ),
    ("umbrella", &[("idle", 0xff, 30.0, 2)]),
    ("strawhat", &[("anim", 0xff, 30.0, 2)]),
    ("tophat", &[("anim", 0xff, 30.0, 2)]),
    ("winterhat", &[("anim", 0xff, 30.0, 2)]),
    ("sewing_kit", &[("idle", 0xff, 30.0, 2)]),
    (
        "seeds",
        &[
            ("idle", 0xff, 30.0, 2),
            ("idle1", 0xff, 30.0, 2),
            ("idle2", 0xff, 30.0, 2),
            ("idle3", 0xff, 30.0, 2),
        ],
    ),
    ("petals", &[("anim", 0xff, 30.0, 2)]),
    ("stinger", &[("idle", 0xff, 30.0, 2)]),
    ("houndstooth", &[("idle", 0xff, 30.0, 2), ("float", 0xff, 30.0, 2)]),
    ("poop", &[("dump", 0xff, 30.0, 12), ("idle", 0xff, 30.0, 2)]),
    ("foliage", &[("anim", 0xff, 30.0, 2), ("cooked", 0xff, 30.0, 2)]),
    (
        "staffs",
        &[
            ("yellowstaff", 0xff, 30.0, 2),
            ("opalstaff", 0xff, 30.0, 2),
            ("redstaff", 0xff, 30.0, 2),
            ("bluestaff", 0xff, 30.0, 2),
            ("purplestaff", 0xff, 30.0, 2),
            ("orangestaff", 0xff, 30.0, 2),
            ("greenstaff", 0xff, 30.0, 2),
        ],
    ),
    (
        "star_hot",
        &[
            ("appear", 0xff, 30.0, 14),
            ("idle_loop", 0xff, 30.0, 24),
            ("disappear", 0xff, 30.0, 14),
        ],
    ),
    (
        "star_cold",
        &[
            ("appear", 0xff, 30.0, 14),
            ("idle_loop", 0xff, 30.0, 24),
            ("idle_loop2", 0xff, 30.0, 24),
            ("idle_loop3", 0xff, 30.0, 24),
            ("disappear", 0xff, 30.0, 14),
        ],
    ),
    (
        "staff_fx",
        &[
            ("staff", 0xff, 30.0, 24),
            ("staff_mount", 0xff, 30.0, 24),
        ],
    ),
];

/// Summary metadata about the loaded world snapshot/map/arena.
#[derive(Clone, Debug)]
pub struct WorldSummary {
    pub shard: ShardKind,
    pub width: u32,
    pub height: u32,
    pub spawn_pos: Vec3,
    /// Actual number of loaded entities instantiated into the live runtime (`EntityStore` + `SpatialIndex` + `Ents`).
    pub hydrated_entity_count: usize,
    /// Subset hydrated via full real DST `SpawnPrefab(name)`.
    pub hydrated_prefab_count: usize,
    /// Subset hydrated as lightweight `EntityScript` + `Transform` + optional obstacle physics records.
    pub hydrated_record_count: usize,
    /// Total input entity descriptors returned by the world loader before hydration.
    pub hydrated_source_count: usize,
    pub world_guid: Guid,
    pub tile_checksum: u64,
    pub world_cycles: u32,
    pub world_phase: String,
    pub world_season: String,
}

#[derive(Clone, Debug)]
struct TileDeltaTracker {
    last_checksum: u32,
    last_tiles: Vec<u16>,
}

impl TileDeltaTracker {
    fn from_map(map: &WorldMap) -> Self {
        Self {
            last_checksum: map.tile_checksum(),
            last_tiles: map.tiles.clone(),
        }
    }

    /// Computes tile mutations relative to the last committed baseline without mutating state.
    fn peek_deltas(&self, map: &WorldMap) -> Vec<TileDelta> {
        let cur_checksum = map.tile_checksum();
        if cur_checksum == self.last_checksum && map.tiles == self.last_tiles {
            return Vec::new();
        }
        let w = map.width as usize;
        let mut deltas = Vec::new();
        if self.last_tiles.len() == map.tiles.len() {
            for (idx, (&old_t, &new_t)) in
                self.last_tiles.iter().zip(map.tiles.iter()).enumerate()
            {
                if old_t != new_t {
                    let tx = (idx % w) as u16;
                    let ty = (idx / w) as u16;
                    deltas.push(TileDelta {
                        tx,
                        ty,
                        new_tile: new_t,
                    });
                }
            }
        }
        deltas
    }

    /// Advances the committed baseline to `map` (called ONLY after output succeeds).
    fn commit(&mut self, map: &WorldMap) {
        self.last_tiles.clone_from(&map.tiles);
        self.last_checksum = map.tile_checksum();
    }
}

/// Complete authoritative DST simulation world (isolated per worker thread, zero global locks).
pub struct Simulation {
    config: SimConfig,
    host: DstLuaHost,
    rpc_queue: SimRpcQueue,
    rpc_handlers: RpcHandlers,
    recorder: Option<ReplayWriter>,
    next_frame_extras: RefCell<FrameReplayExtras>,
    rpc_events: Vec<ReplayEvent>,
    player_guid: Option<Guid>,
    summary: WorldSummary,
    hydrated_entities: Vec<HydratedEntity>,
    hydrated_guids: Vec<Guid>,
    /// Optional decoded `SerializeUserSession` Lua record from the loaded save (Phase 4).
    player_session_lua: Option<String>,
    /// Independent committed tile baseline for the active `ReplayWriter` (`F-039`).
    recorder_tile_tracker: TileDeltaTracker,
    /// Separate tile baseline for manual `capture_replay_frame` calls so manual captures never
    /// steal tile deltas from the active recorder (`F-039`).
    manual_tile_tracker: RefCell<TileDeltaTracker>,
}

/// Summary returned by each [`Simulation::step_tick`] call.
#[derive(Clone, Debug, Default)]
pub struct TickSummary {
    pub tick: u64,
    pub sim_time: f64,
    pub rpcs_delivered: usize,
    pub physics_contacts: usize,
    pub woke_count: usize,
    pub slept_count: usize,
}

fn make_physics_backend(kind: PhysicsBackendKind) -> Result<Box<dyn PhysicsBackend>, SimError> {
    match kind {
        PhysicsBackendKind::FastDst => Ok(Box::new(FastDstPhysics::default())),
        PhysicsBackendKind::Bullet3 => {
            #[cfg(feature = "bullet3")]
            {
                Ok(Box::new(dst_physics::Bullet3Backend::default()))
            }
            #[cfg(not(feature = "bullet3"))]
            {
                Err(SimError::Bullet3NotEnabled)
            }
        }
    }
}

fn resolve_loaded_world(cfg: &SimConfig) -> Result<LoadedWorld, SimError> {
    match &cfg.world {
        WorldInput::Source(WorldSource::DstSave {
            snapshot_path,
            user_session_path,
            shard,
        }) => {
            let pop = match cfg.population_mode {
                SimPopulationMode::FullShard => PopulationMode::FullWorld,
                SimPopulationMode::RoiCrop { center, radius } => {
                    PopulationMode::RegionCropped { center, radius }
                }
            };
            let parsed = load_dst_save(
                snapshot_path,
                user_session_path.as_deref(),
                Some(*shard),
                pop,
            )?;
            Ok(parsed.into_loaded_world())
        }
        WorldInput::Source(src) => {
            let mut loaded = load_world(src)?;
            if let SimPopulationMode::RoiCrop { center, radius } = cfg.population_mode {
                let r2 = radius * radius;
                loaded
                    .entities
                    .retain(|e| e.pos.dist_sq_xz(center) <= r2);
            }
            Ok(loaded)
        }
        WorldInput::EmptyFlat {
            shard,
            width,
            height,
            default_tile,
        } => {
            let map = WorldMap::try_new(*width, *height, *default_tile)?;
            Ok(LoadedWorld::from_parts(
                *shard,
                map,
                RoadManager::new(),
                TopologyGraph::default(),
                GroundCreep::new(*width, *height),
                Vec3::ZERO,
                Vec::new(),
            ))
        }
    }
}

impl Simulation {
    /// Creates a new isolated simulation from `SimConfig` plus shared immutable `ScriptsArchive`
    /// and `AnimCatalog` (cheaply shared via `Arc` across parallel worker threads).
    pub fn new(
        cfg: SimConfig,
        shared_scripts: Arc<ScriptsArchive>,
        shared_anims: Arc<AnimCatalog>,
    ) -> Result<Self, SimError> {
        let loaded = resolve_loaded_world(&cfg)?;
        Self::from_loaded_world(cfg, loaded, shared_scripts, shared_anims)
    }

    /// Creates a new simulation directly from a pre-loaded [`LoadedWorld`].
    pub fn from_loaded_world(
        cfg: SimConfig,
        loaded: LoadedWorld,
        shared_scripts: Arc<ScriptsArchive>,
        shared_anims: Arc<AnimCatalog>,
    ) -> Result<Self, SimError> {
        let shard = loaded.shard;
        let width = loaded.map.width;
        let height = loaded.map.height;
        let spawn_pos = loaded.spawn_pos;
        let tile_checksum = loaded.map.tile_checksum();
        let saved_clock = loaded.clock.clone();
        let hydrated_entities = loaded.entities.clone();
        let player_session_lua = loaded
            .player_session
            .as_ref()
            .map(|s| s.lua_source.clone());
        let recorder_tile_tracker = TileDeltaTracker::from_map(&loaded.map);
        let manual_tile_tracker = recorder_tile_tracker.clone();

        let physics = make_physics_backend(cfg.physics_backend)?;
        let state = HostState::from_loaded_world(cfg.seed, loaded, shared_anims, physics);
        let host = DstLuaHost::new(shared_scripts, state)?;

        let (world_guid, validated_env) = boot_world_runtime(
            &host,
            shard,
            saved_clock.as_ref(),
            cfg.ambient_rgb,
            cfg.enable_dynamic_world,
        )?;
        let rpc_handlers = RpcHandlers::compile(host.lua())?;

        // Actually populate `loaded.entities` into the live `HostState` (`EntityStore` +
        // `SpatialIndex` + Lua `Ents`) so loaded worlds are populated rather than empty (`F-015`).
        let (hydrated_guids, hydrated_prefab_count, hydrated_record_count) =
            hydrate_loaded_entities(&host, &hydrated_entities, spawn_pos, cfg.population_mode)?;
        let hydrated_entity_count = hydrated_guids.len();

        let recorder = if let Some(ref path) = cfg.record_replay {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let st = host.state().borrow();
            let static_world = build_static_world(&st);
            let meta = ReplayMetadata {
                label: cfg.replay_label.clone(),
                world_source: cfg.world.sanitized_desc(),
                shard: shard_to_replay(shard),
                scenario_id: cfg.scenario_id.clone(),
                seed: cfg.seed,
                ..ReplayMetadata::default()
            };
            Some(ReplayWriter::create(path, meta, static_world)?)
        } else {
            None
        };

        let summary = WorldSummary {
            shard,
            width,
            height,
            spawn_pos,
            hydrated_entity_count,
            hydrated_prefab_count,
            hydrated_record_count,
            hydrated_source_count: hydrated_entities.len(),
            world_guid,
            tile_checksum: u64::from(tile_checksum),
            world_cycles: validated_env.cycles,
            world_phase: validated_env.phase.to_owned(),
            world_season: validated_env.season.to_owned(),
        };

        Ok(Self {
            config: cfg,
            host,
            rpc_queue: SimRpcQueue::new(),
            rpc_handlers,
            recorder,
            next_frame_extras: RefCell::default(),
            rpc_events: Vec::new(),
            player_guid: None,
            summary,
            hydrated_entities,
            hydrated_guids,
            player_session_lua,
            recorder_tile_tracker,
            manual_tile_tracker: RefCell::new(manual_tile_tracker),
        })
    }

    /// Executes the exact live-verified 11-step 30 Hz authoritative tick pipeline (`#17` §3):
    ///  1. Drain due client RPCs into Lua -> `WallUpdate(dt32)`
    ///  2. `PhysicsBackend::step(dt32)` (2×1/60s substeps) -> `OnPhysicsCollision` BEFORE `Update`
    ///  3. `PostPhysicsWallUpdate(dt32)`
    ///  4. `clock.advance_tick()` (`tick += 1`); `flush_dirty_netvars()`
    ///  5. `StaticUpdate(dt32)` + `Update(dt32)` (`RunScheduler` -> `StaticCmp` -> `UpdatingEnts` -> `SGManager` -> `BrainManager`)
    ///  6. Native `AnimManager::step(dt32)` AFTER `Update` -> `PushEntityEvent("animover"/"animqueueover")`
    ///  7. Native `LightWorld::step_watchers(dt32)` -> `PushEntityEvent("enterdark"/"enterlight")`
    ///  8. `PostUpdate(dt32)`
    ///  9. Native 2D XZ Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`) -> `OnEntityWake`/`OnEntitySleep`
    /// 10. `MapExplorer::reveal_area(player_pos, 30.0)`
    /// 11. Emit `ReplayFrame` delta to `ReplayWriter` (`DSTRPL01`) when recording!
    pub fn step_tick(&mut self) -> Result<TickSummary, SimError> {
        // Step 1: Drain due RPCs at current tick -> WallUpdate(dt32)
        let cur_tick = self.host.state().borrow().clock.tick;
        let mut due = Vec::new();
        self.rpc_queue.drain_due(cur_tick, &mut due);
        let rpcs_delivered = due.len();
        for item in due {
            self.dispatch_rpc_now(&item.rpc)?;
        }
        self.host.call_wall_update(TICK_DT_F32)?;

        // Step 2: Bullet physics step (2×1/60s) -> OnPhysicsCollision BEFORE Update()!
        let contacts: Vec<ContactEvent> = self.host.step_physics(TICK_DT_F32)?;

        // Step 3: PostPhysicsWallUpdate(dt32)
        self.host.call_post_physics_wall_update(TICK_DT_F32)?;

        // Step 4: Advance authoritative simulation tick + pathfinder delay counters + flush netvars
        let (new_tick, sim_time) = {
            let mut st = self.host.state().borrow_mut();
            st.clock.advance_tick();
            st.pathfinder.step_tick();
            (st.clock.tick, st.clock.time())
        };
        self.host.flush_dirty_netvars()?;

        // Step 5: StaticUpdate + authoritative Lua Update(dt32)
        self.host.call_static_update(TICK_DT_F32)?;
        self.host.call_update(TICK_DT_F32)?;

        // Step 6: Native AnimManager step AFTER Update, BEFORE PostUpdate!
        self.host.step_animations(TICK_DT_F32)?;

        // Step 7: Sync Light emitter world positions (including parented lanternlight/torchfire!)
        // and step native LightWatcher transitions (`enterdark` / `enterlight`)
        {
            let mut st = self.host.state().borrow_mut();
            let em_positions: Vec<(Guid, Vec3)> = st
                .lights
                .emitters()
                .iter()
                .filter(|e| e.enabled)
                .filter_map(|e| {
                    st.entities
                        .get(e.guid)
                        .filter(|r| r.valid)
                        .map(|_| (e.guid, st.entities.world_position(e.guid)))
                })
                .collect();
            for (g, pos) in em_positions {
                st.lights.set_emitter_pos(g, pos);
            }
        }
        self.host.step_light_watchers(TICK_DT_F32)?;

        // Step 8: PostUpdate(dt32)
        self.host.call_post_update(TICK_DT_F32)?;

        // Step 9: Native 2D XZ Activation Hysteresis (`R_wake=64.0u`, `R_sleep=76.8u`)
        let (woke_count, slept_count) = if self.config.enable_activation_hysteresis {
            self.step_activation_hysteresis()?
        } else {
            (0, 0)
        };

        // Step 10: Automatic minimap reveal around alive player (`PLAYER_REVEAL_RADIUS = 30.0u`)
        if self.config.auto_reveal_minimap {
            if let Some(pg) = self.player_guid {
                let mut st = self.host.state().borrow_mut();
                if st.entities.is_valid(pg) && st.map_explorer.enabled {
                    let pos = st.entities.world_position(pg);
                    let HostState {
                        ref map,
                        ref mut map_explorer,
                        ..
                    } = *st;
                    map_explorer.reveal_area(map, pos, PLAYER_REVEAL_RADIUS);
                }
            }
        }

        // Step 11: Capture & stream replay frame if recorder is active; advance recorder
        // tile baseline ONLY after `push_frame` succeeds (`F-039`).
        if self.recorder.is_some() {
            let events = self.drain_lua_traced_events(new_tick as u32, sim_time)?;
            let tile_deltas = {
                let st = self.host.state().borrow();
                self.recorder_tile_tracker.peek_deltas(&st.map)
            };
            let mut frame = capture_frame(&self.host, self.player_guid, events, tile_deltas)?;
            std::mem::take(self.next_frame_extras.get_mut()).apply(&mut frame);
            frame.events.append(&mut self.rpc_events);
            if let Some(ref mut writer) = self.recorder {
                writer.push_frame(&frame)?;
                let st = self.host.state().borrow();
                self.recorder_tile_tracker.commit(&st.map);
            }
        }

        Ok(TickSummary {
            tick: new_tick,
            sim_time,
            rpcs_delivered,
            physics_contacts: contacts.len(),
            woke_count,
            slept_count,
        })
    }

    /// Runs `n` sequential authoritative 30 Hz ticks.
    pub fn step_ticks(&mut self, n: u64) -> Result<(), SimError> {
        for _ in 0..n {
            self.step_tick()?;
        }
        Ok(())
    }

    /// Evaluates DST's exact C++ 2D X/Z sleep/wake hysteresis (`#17` §7.1):
    /// - Asleep -> Awake when `dx^2 + dz^2 <= 4096.0` (`64.0u`)
    /// - Awake -> Asleep when `dx^2 + dz^2 > 5898.24` (`76.8u`) and `can_sleep == true`
    ///
    /// Entities with `sleep_state_pending == true` receive their initial Wake or Sleep event!
    fn step_activation_hysteresis(&self) -> Result<(usize, usize), SimError> {
        let Some(pg) = self.player_guid else {
            return Ok((0, 0));
        };
        let (to_wake, to_sleep) = {
            let st = self.host.state().borrow();
            if !st.entities.is_valid(pg) {
                return Ok((0, 0));
            }
            let player_pos = st.entities.world_position(pg);
            let mut wake = Vec::new();
            let mut sleep = Vec::new();
            let mut candidates: Vec<(Guid, bool, bool, bool, Vec3)> = st
                .entities
                .iter_valid()
                .filter(|r| {
                    r.guid != self.summary.world_guid
                        && r.guid != pg
                        && r.has_transform
                        && r.parent.is_none()
                })
                .map(|r| {
                    (
                        r.guid,
                        r.awake,
                        r.sleep_state_pending,
                        r.can_sleep,
                        st.entities.world_position(r.guid),
                    )
                })
                .collect();
            candidates.sort_unstable_by_key(|c| c.0);

            for (g, awake, pending, can_sleep, pos) in candidates {
                let d2 = pos.dist_sq_xz(player_pos);
                if pending {
                    if !can_sleep || d2 <= WAKE_RADIUS_SQ {
                        wake.push(g);
                    } else {
                        sleep.push(g);
                    }
                } else if !awake && (!can_sleep || d2 <= WAKE_RADIUS_SQ) {
                    wake.push(g);
                } else if awake && can_sleep && d2 > SLEEP_RADIUS_SQ {
                    sleep.push(g);
                }
            }
            (wake, sleep)
        };

        for g in &to_wake {
            self.host.call_on_entity_wake(*g)?;
        }
        for g in &to_sleep {
            self.host.call_on_entity_sleep(*g)?;
        }
        Ok((to_wake.len(), to_sleep.len()))
    }

    /// Replace telemetry for the next recorded tick (or next manual capture without a writer).
    pub fn set_next_frame_extras(&mut self, extras: FrameReplayExtras) {
        *self.next_frame_extras.get_mut() = extras;
    }

    fn record_rpc(&mut self, kind: EventKind, rpc: &SimRpc) {
        if self.recorder.is_none() {
            return;
        }
        let (name, target) = match rpc {
            SimRpc::EvalLua(_) => return, // Scenario scripts are not client RPCs.
            SimRpc::DirectWalking { .. } => ("DirectWalking", None),
            SimRpc::StopWalking => ("StopWalking", None),
            SimRpc::LeftClick { target, .. } => ("LeftClick", *target),
            SimRpc::RightClick { target, .. } => ("RightClick", *target),
            SimRpc::AttackButton { target, .. } => ("AttackButton", *target),
            SimRpc::UseItemFromInvTile { item, .. } => ("UseItemFromInvTile", Some(*item)),
            SimRpc::DropItemFromInvTile { item, .. } => ("DropItemFromInvTile", Some(*item)),
            SimRpc::ControllerUseItemOnItemFromInvTile { item, .. } => {
                ("ControllerUseItemOnItemFromInvTile", Some(*item))
            }
            SimRpc::ControllerUseItemOnSceneFromInvTile { target, .. } => {
                ("ControllerUseItemOnSceneFromInvTile", Some(*target))
            }
            SimRpc::MakeRecipeFromMenu { .. } => ("MakeRecipeFromMenu", None),
        };
        self.rpc_events.push(ReplayEvent {
            tick: self.tick() as u32,
            sim_t: self.sim_time(),
            kind,
            actor: self.player_guid,
            target,
            detail: name.to_owned(),
            ..Default::default()
        });
    }

    /// Enqueues a client RPC for delivery at `deliver_tick` (enforcing FIFO monotonicity).
    pub fn enqueue_rpc(&mut self, deliver_tick: u64, rpc: SimRpc) -> u64 {
        self.record_rpc(EventKind::RpcQueued, &rpc);
        self.rpc_queue.push(deliver_tick, rpc)
    }

    /// Dispatches a typed client RPC using this VM's precompiled handlers.
    pub fn dispatch_rpc_now(&mut self, rpc: &SimRpc) -> Result<(), SimError> {
        let h = &self.rpc_handlers;
        match (self.player_guid, rpc) {
            // Explicit parity-driver scripts are independent of the active player.
            (_, SimRpc::EvalLua(code)) => return self.exec_lua(code),
            (None, _) => return Ok(()),
            (Some(pg), SimRpc::DirectWalking { dx, dz }) => h.walk.call::<()>((pg.0, *dx, *dz))?,
            (Some(pg), SimRpc::StopWalking) => h.stop.call::<()>(pg.0)?,
            (
                Some(pg),
                SimRpc::LeftClick {
                    action_name,
                    x,
                    z,
                    target,
                },
            ) => {
                h.click.call::<()>((
                    pg.0,
                    action_name.as_str(),
                    *x,
                    *z,
                    target.map_or(0, |g| g.0),
                    false,
                ))?;
            }
            (
                Some(pg),
                SimRpc::RightClick {
                    action_name,
                    x,
                    z,
                    target,
                },
            ) => {
                h.click.call::<()>((
                    pg.0,
                    action_name.as_str(),
                    *x,
                    *z,
                    target.map_or(0, |g| g.0),
                    true,
                ))?;
            }
            (Some(pg), SimRpc::AttackButton { target, force }) => {
                h.attack
                    .call::<()>((pg.0, target.map_or(0, |g| g.0), *force))?;
            }
            (Some(pg), SimRpc::UseItemFromInvTile { action_name, item }) => {
                h.use_item
                    .call::<()>((pg.0, action_name.as_str(), item.0))?;
            }
            (Some(pg), SimRpc::DropItemFromInvTile { item, single }) => {
                h.drop_item.call::<()>((pg.0, item.0, *single))?;
            }
            (
                Some(pg),
                SimRpc::ControllerUseItemOnItemFromInvTile {
                    action_name,
                    item,
                    active_item,
                },
            ) => {
                h.apply_to_item
                    .call::<()>((pg.0, action_name.as_str(), item.0, active_item.0))?;
            }
            (
                Some(pg),
                SimRpc::ControllerUseItemOnSceneFromInvTile {
                    action_name,
                    item,
                    target,
                },
            ) => {
                h.apply_to_scene
                    .call::<()>((pg.0, action_name.as_str(), item.0, target.0))?;
            }
            (Some(pg), SimRpc::MakeRecipeFromMenu { recipe_name }) => {
                h.craft.call::<()>((pg.0, recipe_name.as_str()))?;
            }
        }
        self.record_rpc(EventKind::RpcDelivered, rpc);
        Ok(())
    }

    fn drain_lua_traced_events(
        &self,
        fallback_tick: u32,
        sim_t: f64,
    ) -> Result<Vec<ReplayEvent>, SimError> {
        let Ok(drain_fn) = self
            .host
            .lua()
            .globals()
            .raw_get::<Function>("_DST_SIM_DRAIN_EVENTS")
        else {
            return Ok(Vec::new());
        };
        let tbl: Table = drain_fn.call(())?;
        let mut out = Vec::with_capacity(tbl.raw_len());
        for row in tbl.sequence_values::<Table>() {
            let row = row?;
            let tick = row.raw_get::<u32>("tick").unwrap_or(fallback_tick);
            let guid = row.raw_get::<u32>("guid").unwrap_or(0);
            let prefab = row.raw_get::<String>("prefab").unwrap_or_default();
            let ev = row.raw_get::<String>("event").unwrap_or_default();
            let detail = row.raw_get::<String>("detail").unwrap_or_default();
            out.push(ReplayEvent {
                tick,
                sim_t,
                kind: if ev == "death" && guid != 0 && Some(Guid(guid)) != self.player_guid {
                    EventKind::Kill
                } else {
                    classify_event_kind(&ev)
                },
                actor: if guid > 0 { Some(Guid(guid)) } else { None },
                target: None,
                value: 0.0,
                detail: if detail.is_empty() {
                    format!("{prefab}:{ev}")
                } else {
                    format!("{prefab}:{ev} {detail}")
                },
            });
        }
        Ok(out)
    }

    /// Spawns a registered DST prefab at `pos` and wakes it cleanly.
    pub fn spawn_prefab(&mut self, prefab: &str, pos: Vec3) -> Result<Guid, SimError> {
        let guid_raw: u32 = self
            .host
            .lua()
            .load(
                r#"
                local name, x, y, z = ...
                local inst = SpawnPrefab(name)
                if not inst then error("SpawnPrefab returned nil for " .. tostring(name)) end
                if inst.Transform then inst.Transform:SetPosition(x, y, z) end
                return inst.GUID
                "#,
            )
            .call((prefab, pos.x as f64, pos.y as f64, pos.z as f64))?;
        let guid = Guid(guid_raw);
        self.host.call_on_entity_wake(guid)?;
        Ok(guid)
    }

    /// Executes an arbitrary Lua snippet in the authoritative simulation VM.
    pub fn exec_lua(&self, code: &str) -> Result<(), SimError> {
        self.host.lua().load(code).exec()?;
        Ok(())
    }

    /// Captures a one-off [`ReplayFrame`] without mutating the active recorder's tile delta
    /// baseline (`F-039`).
    pub fn capture_replay_frame(&self) -> Result<ReplayFrame, SimError> {
        let (tick, sim_t, tile_deltas) = {
            let st = self.host.state().borrow();
            let deltas = self.manual_tile_tracker.borrow().peek_deltas(&st.map);
            (st.clock.tick as u32, st.clock.time(), deltas)
        };
        let events = self.drain_lua_traced_events(tick, sim_t)?;
        let mut frame = capture_frame(&self.host, self.player_guid, events, tile_deltas)?;
        if self.recorder.is_none() {
            self.next_frame_extras.take().apply(&mut frame);
        }
        let st = self.host.state().borrow();
        self.manual_tile_tracker.borrow_mut().commit(&st.map);
        Ok(frame)
    }

    /// Bind a staged replay to the telemetry generated for this run.
    pub fn set_recording_id(&mut self, id: String) -> Result<(), SimError> {
        self.recorder
            .as_mut()
            .ok_or_else(|| SimError::InvalidConfig("recording requires a replay writer".into()))?
            .meta_mut()
            .recording_id = Some(id);
        Ok(())
    }

    /// Finalizes and flushes the `.dstreplay` footer seek index (must be called before dropping
    /// a recording simulation to produce a valid seekable `DSTRPL01` file!).
    pub fn finish_replay(&mut self) -> Result<(), SimError> {
        if let Some(writer) = self.recorder.take() {
            writer.finish()?;
        }
        Ok(())
    }

    pub fn wake_entity(&mut self, guid: Guid) -> Result<(), SimError> {
        self.host.call_on_entity_wake(guid)?;
        Ok(())
    }

    pub fn sleep_entity(&mut self, guid: Guid) -> Result<(), SimError> {
        self.host.call_on_entity_sleep(guid)?;
        Ok(())
    }

    #[inline]
    pub fn tick(&self) -> u64 {
        self.host.state().borrow().clock.tick
    }

    #[inline]
    pub fn sim_time(&self) -> f64 {
        self.host.state().borrow().clock.time()
    }

    #[inline]
    pub fn host(&self) -> &DstLuaHost {
        &self.host
    }

    #[inline]
    pub fn player_guid(&self) -> Option<Guid> {
        self.player_guid
    }

    pub fn set_player_guid(&mut self, guid: Option<Guid>) {
        let prev_to_clear = self.player_guid.filter(|&prev| Some(prev) != guid);
        let bound_uid: Option<(Guid, String)> = {
            let mut st = self.host.state().borrow_mut();
            if let Some(prev) = prev_to_clear {
                let prev_uid = st.entities.get(prev).map(|r| r.user_id.clone());
                if let Some(rec) = st.entities.get_mut(prev) {
                    rec.user_id.clear();
                    rec.client_name.clear();
                }
                if let Some(uid) = prev_uid.filter(|u| !u.is_empty()) {
                    st.unregister_client_user(&uid);
                }
            }
            self.player_guid = guid;
            if let Some(pg) = guid {
                let uid = st.net_config.local_user_id.clone();
                let name = st.net_config.local_user_name.clone();
                let prefab = st
                    .entities
                    .get(pg)
                    .map(|r| {
                        if r.prefab.is_empty() {
                            "wilson".to_owned()
                        } else {
                            r.prefab.clone()
                        }
                    })
                    .unwrap_or_else(|| "wilson".to_owned());
                if let Some(rec) = st.entities.get_mut(pg) {
                    rec.user_id = uid.clone();
                    rec.client_name = name.clone();
                }
                st.register_client_user(ClientUserRecord::new(
                    uid.clone(),
                    name,
                    prefab,
                    true,
                    Some(pg),
                ));
                Some((pg, uid))
            } else {
                None
            }
        };
        // Synchronize Lua `Ents[guid].userid` on both displaced and newly bound player entities
        // so `SerializeUserSession` / `DeleteUserSession` native-ownership checks stay 1:1 with
        // Rust `HostState::registered_clients` without requiring manual Lua assignment (`F-070`).
        let lua = self.host.lua();
        if let Ok(ents) = lua.globals().raw_get::<Table>("Ents") {
            if let Some(prev) = prev_to_clear {
                if let Ok(ent_tbl) = ents.raw_get::<Table>(prev.0) {
                    let _ = ent_tbl.raw_set("userid", "");
                }
            }
            if let Some((pg, uid)) = bound_uid {
                if let Ok(ent_tbl) = ents.raw_get::<Table>(pg.0) {
                    let _ = ent_tbl.raw_set("userid", uid.as_str());
                }
            }
        }
    }

    #[inline]
    pub fn world_summary(&self) -> &WorldSummary {
        &self.summary
    }

    #[inline]
    pub fn hydrated_entities(&self) -> &[HydratedEntity] {
        &self.hydrated_entities
    }

    #[inline]
    pub fn hydrated_guids(&self) -> &[Guid] {
        &self.hydrated_guids
    }

    #[inline]
    pub fn pending_rpc_count(&self) -> usize {
        self.rpc_queue.len()
    }

    #[inline]
    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// Fast-forwards dynamic `TheWorld.net` components (`clock`, `seasons`, `worldtemperature`,
    /// `weather`/`caveweather`, `nightmareclock`) by `dt_secs` via Klei's native `LongUpdate(dt)`
    /// and flushes dirty netvars + dynamic ambient lighting.
    pub fn advance_world_clock(&mut self, dt_secs: f32) -> Result<(), SimError> {
        if !dt_secs.is_finite() || dt_secs < 0.0 {
            return Err(SimError::InvalidConfig(format!(
                "advance_world_clock requires finite non-negative dt_secs, got {dt_secs}"
            )));
        }
        let lua = self.host.lua();
        let f: Function = lua
            .load(
                r#"
                local dt = ...
                if TheWorld == nil or TheWorld.net == nil then
                    error("advance_world_clock requires an active TheWorld.net")
                end
                if TheWorld.net.components == nil or TheWorld.net.components.clock == nil then
                    error("advance_world_clock requires SimConfig::enable_dynamic_world = true")
                end
                TheWorld.net:LongUpdate(dt)
                TheWorld.net.entity:FlushLocalDirtyNetVars()
                -- Second zero-dt pass emits `phasechanged`/`cycleschanged`/`moonphasechanged2`
                -- for any netvar dirty flags raised during `LongUpdate(dt)`.
                TheWorld.net:LongUpdate(0)
                TheWorld.net.entity:FlushLocalDirtyNetVars()
                "#,
            )
            .set_name("@dst_sim_advance_world_clock")
            .into_function()?;
        f.call::<()>(dt_secs as f64)?;
        self.host.flush_dirty_netvars()?;
        self.host
            .lua()
            .load("if TheWorld and TheWorld._sync_dynamic_ambient then TheWorld._sync_dynamic_ambient() end")
            .exec()?;
        Ok(())
    }

    /// Restores the saved `SerializeUserSession` Lua payload captured from the loaded DST save
    /// onto `player_guid` using a strict sandboxed decoder + `SetPersistData` / `LoadPostPass`.
    /// Returns `Ok(true)` when a user session was present and restored, `Ok(false)` when none.
    pub fn restore_user_session(&mut self, player_guid: Guid) -> Result<bool, SimError> {
        let Some(src) = self.player_session_lua.clone() else {
            return Ok(false);
        };
        self.restore_user_session_lua(player_guid, &src)?;
        Ok(true)
    }

    /// Restores an arbitrary `SerializeUserSession` / `GetSaveRecord` Lua payload string onto
    /// `player_guid` (`POPULATING = true` -> sandboxed decode -> `SetPersistData` -> `LoadPostPass`).
    pub fn restore_user_session_lua(
        &mut self,
        player_guid: Guid,
        lua_source: &str,
    ) -> Result<(), SimError> {
        let lua = self.host.lua();
        let restore_fn: Function = lua
            .load(
                r#"
                local pguid, src = ...
                local player = Ents[pguid]
                if player == nil or not player:IsValid() then
                    error("restore_user_session_lua: invalid player GUID " .. tostring(pguid))
                end
                local loader, load_err = loadstring(src, "@user_session_record")
                if not loader then
                    error("restore_user_session_lua: syntax error: " .. tostring(load_err))
                end
                -- Strict zero-global sandbox for saved DataDumper table literals.
                setfenv(loader, {})
                local ok_dec, record = pcall(loader)
                if not ok_dec or type(record) ~= "table" then
                    error("restore_user_session_lua: failed to decode save table: " .. tostring(record))
                end
                local data = record.data or record
                if type(data) ~= "table" then
                    error("restore_user_session_lua: decoded record has non-table data")
                end
                local prev_pop = POPULATING
                POPULATING = true
                local ok_apply, apply_err = pcall(function()
                    local newents = {}
                    if record.id ~= nil then
                        newents[record.id] = { entity = player, data = data }
                    end
                    player:SetPersistData(data, newents)
                    if player.LoadPostPass ~= nil then
                        player:LoadPostPass(newents, data)
                    end
                end)
                POPULATING = prev_pop
                if not ok_apply then
                    error("restore_user_session_lua: SetPersistData/LoadPostPass failed: " .. tostring(apply_err))
                end
                "#,
            )
            .set_name("@dst_sim_restore_user_session")
            .into_function()?;
        restore_fn.call::<()>((player_guid.0, lua_source))?;
        self.host.flush_dirty_netvars()?;
        Ok(())
    }
}

impl Drop for Simulation {
    fn drop(&mut self) {
        let _ = self.finish_replay();
    }
}

/// Hydrates loaded world entity descriptors into the live runtime (`EntityStore`, `SpatialIndex`,
/// optional obstacle physics, and Lua `Ents`) so saved worlds and arenas have real participating
/// entities rather than an empty store (`F-015`).
fn hydrate_loaded_entities(
    host: &DstLuaHost,
    entities: &[HydratedEntity],
    spawn_pos: Vec3,
    pop_mode: SimPopulationMode,
) -> Result<(Vec<Guid>, usize, usize), SimError> {
    if entities.is_empty() {
        return Ok((Vec::new(), 0, 0));
    }

    for (idx, he) in entities.iter().enumerate() {
        if he.prefab.is_empty() {
            return Err(SimError::InvalidConfig(format!(
                "hydrated entity[{idx}] has empty prefab name"
            )));
        }
        if !he.pos.x.is_finite() || !he.pos.y.is_finite() || !he.pos.z.is_finite() {
            return Err(SimError::InvalidConfig(format!(
                "hydrated entity[{idx}] ('{}') has non-finite position {:?}",
                he.prefab, he.pos
            )));
        }
    }

    let full_prefab_center = match pop_mode {
        SimPopulationMode::RoiCrop { center, .. } => center,
        SimPopulationMode::FullShard => spawn_pos,
    };
    let allow_all_full =
        matches!(pop_mode, SimPopulationMode::RoiCrop { .. }) || entities.len() <= 256;

    let lua = host.lua();
    let specs = lua.create_table_with_capacity(entities.len(), 0)?;
    for (i, he) in entities.iter().enumerate() {
        let row = lua.create_table_with_capacity(0, 9)?;
        row.raw_set("prefab", he.prefab.as_str())?;
        row.raw_set("x", he.pos.x as f64)?;
        row.raw_set("y", he.pos.y as f64)?;
        row.raw_set("z", he.pos.z as f64)?;
        row.raw_set("radius", he.radius.unwrap_or(0.0) as f64)?;
        if let Some(sid) = he.save_id {
            row.raw_set("save_id", sid)?;
        }
        if let Some(ref dlua) = he.data_lua {
            row.raw_set("data_lua", dlua.as_str())?;
        }
        if let Some(ref scen) = he.scenario {
            row.raw_set("scenario", scen.as_str())?;
        }
        let near_active =
            allow_all_full || he.pos.dist_sq_xz(full_prefab_center) <= SLEEP_RADIUS_SQ;
        row.raw_set(
            "try_full",
            near_active && is_full_hydration_prefab(&he.prefab),
        )?;
        specs.raw_set(i + 1, row)?;
    }

    let hydrate_fn: Function = lua
        .load(
            r#"
            local specs = ...
            local guids = {}
            local full_count = 0
            local rec_count = 0
            local newents = {}
            local postpass_list = {}

            local function decode_persist_table(src)
                if type(src) ~= "string" or #src == 0 then
                    return nil
                end
                local loader = loadstring("return " .. src, "@save_entity_data")
                if not loader then
                    return nil
                end
                -- Strict empty-env sandbox: DataDumper literals contain no globals or calls.
                setfenv(loader, {})
                local ok, tbl = pcall(loader)
                if ok and type(tbl) == "table" then
                    return tbl
                end
                return nil
            end

            local prev_pop = POPULATING
            POPULATING = true
            local ok_all, err_all = pcall(function()
                -- Pass 1: Spawn entities & index `newents[save_id]` under `POPULATING = true`.
                for i = 1, #specs do
                    local s = specs[i]
                    local inst = nil
                    local is_full = false
                    if s.try_full then
                        -- Required active gameplay prefab (`F-015`): propagate any spawn failure cleanly!
                        local ok, spawned = pcall(SpawnPrefab, s.prefab)
                        if not ok then
                            error(string.format(
                                "required gameplay prefab '%s' at (%.2f, %.2f, %.2f) failed to spawn: %s",
                                tostring(s.prefab), s.x, s.y, s.z, tostring(spawned)
                            ))
                        end
                        if spawned == nil or not spawned:IsValid() then
                            error(string.format(
                                "required gameplay prefab '%s' at (%.2f, %.2f, %.2f) returned nil or invalid entity",
                                tostring(s.prefab), s.x, s.y, s.z
                            ))
                        end
                        inst = spawned
                        is_full = true
                    else
                        -- Deliberately lightweight background/unregistered entity record
                        inst = CreateEntity(s.prefab)
                        inst:SetPrefabName(s.prefab)
                        inst.entity:AddTransform()
                        if s.radius and s.radius > 0 then
                            MakeObstaclePhysics(inst, s.radius)
                        end
                    end
                    if inst.Transform then
                        inst.Transform:SetPosition(s.x, s.y, s.z)
                    end
                    local decoded_data = is_full and decode_persist_table(s.data_lua) or nil
                    if s.save_id ~= nil then
                        newents[s.save_id] = { entity = inst, data = decoded_data }
                    end
                    if is_full and (decoded_data ~= nil or s.scenario ~= nil) then
                        postpass_list[#postpass_list + 1] = {
                            inst = inst,
                            data = decoded_data,
                            scenario = s.scenario,
                        }
                    end
                    inst.sleepstatepending = true
                    guids[#guids + 1] = inst.GUID
                    if is_full then
                        full_count = full_count + 1
                    else
                        rec_count = rec_count + 1
                    end
                end

                -- Pass 2a: Restore component persist data (`SetPersistData`) once `newents` is populated.
                for i = 1, #postpass_list do
                    local entry = postpass_list[i]
                    local inst = entry.inst
                    if inst ~= nil and inst:IsValid() then
                        local ent_label = tostring(inst.prefab or "?") .. ":" .. tostring(inst.GUID or "?")
                        if entry.data ~= nil and inst.SetPersistData ~= nil then
                            local ok_p, err_p = pcall(inst.SetPersistData, inst, entry.data, newents)
                            if not ok_p then
                                error("SetPersistData failed for " .. ent_label .. ": " .. tostring(err_p))
                            end
                        end
                        if entry.scenario ~= nil and inst.AddComponent ~= nil then
                            local ok_s, err_s = pcall(function()
                                if inst.components.scenariorunner == nil then
                                    inst:AddComponent("scenariorunner")
                                end
                                inst.components.scenariorunner:SetScript(entry.scenario)
                            end)
                            if not ok_s then
                                error("scenario restore failed for " .. ent_label .. ": " .. tostring(err_s))
                            end
                        end
                    end
                end

                -- Pass 2b: Cross-entity reference linking (`LoadPostPass`: homeseeker, herd, follower, container).
                for i = 1, #postpass_list do
                    local entry = postpass_list[i]
                    local inst = entry.inst
                    if inst ~= nil and inst:IsValid() and inst.LoadPostPass ~= nil then
                        local ent_label = tostring(inst.prefab or "?") .. ":" .. tostring(inst.GUID or "?")
                        local ok_l, err_l = pcall(inst.LoadPostPass, inst, newents, entry.data)
                        if not ok_l then
                            error("LoadPostPass failed for " .. ent_label .. ": " .. tostring(err_l))
                        end
                    end
                end
            end)
            POPULATING = prev_pop
            if not ok_all then
                error(err_all)
            end
            return guids, full_count, rec_count
            "#,
        )
        .set_name("@dst_sim_hydrate_entities")
        .into_function()?;

    let (guids_tbl, full_count, rec_count): (Table, usize, usize) = hydrate_fn.call(specs)?;
    let mut guids = Vec::with_capacity(guids_tbl.raw_len());
    for g in guids_tbl.sequence_values::<u32>() {
        guids.push(Guid(g?));
    }

    // Mark hydrated entities as sleep-state-pending in Rust `EntityStore` so the first
    // `step_activation_hysteresis` pass wakes those within 64u of the player and sleeps distant ones.
    {
        let mut st = host.state().borrow_mut();
        for &g in &guids {
            if let Some(rec) = st.entities.get_mut(g) {
                rec.awake = false;
                rec.sleep_state_pending = true;
            }
        }
    }

    Ok((guids, full_count, rec_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    fn require_live_tests() -> bool {
        std::env::var("DST_REQUIRE_LIVE_TESTS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    fn resolve_scripts_zip_from(
        env_override: Option<&OsStr>,
        candidates: &[PathBuf],
        require_live: bool,
    ) -> Result<Option<PathBuf>, String> {
        if let Some(raw) = env_override.filter(|s| !s.is_empty()) {
            let pb = PathBuf::from(raw);
            if pb.is_file() {
                return Ok(Some(pb));
            }
            return Err(format!(
                "DST_SCRIPTS_ZIP ({}) does not exist or is not a file",
                pb.display()
            ));
        }
        if let Some(found) = candidates.iter().find(|p| p.is_file()) {
            return Ok(Some(found.clone()));
        }
        if require_live {
            return Err(
                "DST_REQUIRE_LIVE_TESTS=1 requires DST scripts.zip (set DST_SCRIPTS_ZIP)"
                    .to_owned(),
            );
        }
        Ok(None)
    }

    fn find_local_scripts_zip() -> Result<Option<PathBuf>, String> {
        let env_override = std::env::var_os("DST_SCRIPTS_ZIP");
        let candidates = [
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.local/scripts.zip"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../.local/scripts.zip"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../dst-mcp/.local/scripts.zip"),
        ];
        resolve_scripts_zip_from(env_override.as_deref(), &candidates, require_live_tests())
    }

    fn build_synthetic_wilson_anim_catalog() -> Arc<AnimCatalog> {
        build_synthetic_anim_catalog_with_banks(&[])
    }

    fn build_synthetic_anim_catalog_with_banks(
        extra_banks: &[(&str, &[FixtureClip])],
    ) -> Arc<AnimCatalog> {
        let make_bank = |bank: &str, clips: &[(&str, u32)]| -> Vec<u8> {
            let bank_hash = dst_core::klei_hash(bank);
            let total_frames: u32 = clips.iter().map(|c| c.1).sum();
            let mut buf = Vec::new();
            buf.extend_from_slice(b"ANIM");
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&total_frames.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(clips.len() as u32).to_le_bytes());
            for &(name, nframes) in clips {
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.push(0xFFu8); // facing byte (all facings)
                buf.extend_from_slice(&bank_hash.to_le_bytes());
                buf.extend_from_slice(&30.0f32.to_le_bytes());
                buf.extend_from_slice(&nframes.to_le_bytes());
                for _ in 0..nframes {
                    buf.extend_from_slice(&0.0f32.to_le_bytes()); // x
                    buf.extend_from_slice(&0.0f32.to_le_bytes()); // y
                    buf.extend_from_slice(&1.0f32.to_le_bytes()); // w
                    buf.extend_from_slice(&1.0f32.to_le_bytes()); // h
                    buf.extend_from_slice(&0u32.to_le_bytes()); // num_events
                    buf.extend_from_slice(&0u32.to_le_bytes()); // num_elements
                }
            }
            buf.extend_from_slice(&1u32.to_le_bytes()); // 1 hash-table entry
            buf.extend_from_slice(&bank_hash.to_le_bytes());
            buf.extend_from_slice(&(bank.len() as u32).to_le_bytes());
            buf.extend_from_slice(bank.as_bytes());
            buf
        };
        let mut cat = AnimCatalog::empty();
        cat.insert_anim_bin(&make_bank(
            "wilson",
            &[
                ("idle_loop", 66),
                ("idle_wilson", 66),
                ("idle_inaction", 77),
                ("item_in", 16),
                ("item_out", 16),
                ("item_hat", 16),
                ("pickup", 5),
                ("pickup_pst", 10),
                ("give", 12),
                ("give_pst", 6),
                ("quick_eat_pre", 12),
                ("quick_eat", 12),
                ("eat_pre", 8),
                ("eat", 98),
                ("run_pre", 4),
                ("run_loop", 16),
                ("run_pst", 8),
                ("build_pre", 4),
                ("build_loop", 16),
                ("build_pst", 8),
                ("heavy_idle", 20),
                ("heavy_pickup", 5),
                ("heavy_pickup_pst", 10),
                ("heavy_walk_pre", 4),
                ("heavy_walk", 16),
                ("heavy_walk_pst", 8),
            ],
        ))
        .expect("minimal synthetic wilson anim catalog");
        cat.insert_anim_bin(&make_bank(
            "lantern",
            &[
                ("idle_off", 1),
                ("idle_on", 1),
                ("idle_on_carry", 1),
                ("idle_off_carry", 1),
            ],
        ))
        .expect("minimal synthetic lantern anim catalog");
        cat.insert_anim_bin(&make_bank("bulb", &[("idle", 1), ("idle_loop", 1)]))
            .expect("minimal synthetic bulb anim catalog");
        cat.insert_anim_bin(&make_bank("carrot", &[("idle", 1)]))
            .expect("minimal synthetic carrot anim catalog");
        cat.insert_anim_bin(&make_bank("rocks", &[("f1", 1), ("f2", 1), ("f3", 1)]))
            .expect("minimal synthetic rocks anim catalog");
        cat.insert_anim_bin(&make_bank("axe", &[("idle", 1)]))
            .expect("minimal synthetic axe anim catalog");
        cat.insert_anim_bin(&make_bank("armor_wood", &[("anim", 1)]))
            .expect("minimal synthetic armor_wood anim catalog");
        for &(bank, clips) in extra_banks {
            let pairs: Vec<(&str, u32)> = clips.iter().map(|&(name, _, _, n)| (name, n)).collect();
            cat.insert_anim_bin(&make_bank(bank, &pairs))
                .expect("synthetic extra bank anim catalog");
        }
        Arc::new(cat)
    }

    fn resolve_anim_catalog_from(
        env_data_dir: Option<&OsStr>,
        default_steam_data_dir: Option<&Path>,
        require_live: bool,
    ) -> Result<Arc<AnimCatalog>, String> {
        let load_real = |dir: &Path, label: &str| -> Result<Arc<AnimCatalog>, String> {
            if !dir.is_dir() {
                return Err(format!(
                    "{label} ({}) does not exist or is not a directory",
                    dir.display()
                ));
            }
            if !dir.join("anim").is_dir() {
                return Err(format!(
                    "{label} ({}) is missing required anim/ directory",
                    dir.display()
                ));
            }
            let cat = AnimCatalog::load_from_dst_data_dir(dir, false)
                .map_err(|e| format!("{label} ({}) failed to load anim catalog: {e}", dir.display()))?;
            if cat.stats().distinct_banks == 0 {
                return Err(format!(
                    "{label} ({}) loaded zero animation banks",
                    dir.display()
                ));
            }
            Ok(Arc::new(cat))
        };

        if let Some(raw) = env_data_dir.filter(|s| !s.is_empty()) {
            return load_real(Path::new(raw), "DST_DATA_DIR");
        }
        if require_live {
            if let Some(dir) = default_steam_data_dir {
                if dir.join("anim").is_dir() {
                    return load_real(dir, "DST_REQUIRE_LIVE_TESTS Steam data dir");
                }
            }
            return Err(
                "DST_REQUIRE_LIVE_TESTS=1 requires a readable DST data/anim directory (set DST_DATA_DIR); refusing synthetic anim fallback"
                    .to_owned(),
            );
        }
        Ok(build_synthetic_wilson_anim_catalog())
    }

    fn load_test_wilson_anim_catalog() -> Result<Arc<AnimCatalog>, String> {
        let env_data_dir = std::env::var_os("DST_DATA_DIR");
        let default_steam = std::env::var_os("HOME")
            .filter(|s| !s.is_empty())
            .map(|h| {
                PathBuf::from(h).join(
                    "Library/Application Support/Steam/steamapps/common/Don't Starve Together/dontstarve_steam.app/Contents/data",
                )
            });
        resolve_anim_catalog_from(
            env_data_dir.as_deref(),
            default_steam.as_deref(),
            require_live_tests(),
        )
    }

    /// Regression for `F-015`: a required active gameplay prefab whose `SpawnPrefab` fails MUST
    /// propagate `Err(SimError)` instead of silently falling back to an inert `CreateEntity` record.
    #[test]
    fn f015_required_gameplay_prefab_failure_propagates_without_fallback() {
        let Some(zip_path) =
            find_local_scripts_zip().expect("F-015 test scripts.zip resolution failed")
        else {
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = Arc::new(AnimCatalog::empty());
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 16,
                height: 16,
                default_tile: dst_world::world_tiles::GRASS,
            },
            seed: 42,
            ..SimConfig::default()
        };
        let sim = Simulation::new(cfg, scripts, anims).expect("boot F-015 test sim");

        // Break `SpawnPrefab` for a required gameplay prefab (`pillar_ruins`)
        sim.exec_lua(
            r#"
            local orig = SpawnPrefab
            SpawnPrefab = function(name, ...)
                if name == "pillar_ruins" then
                    error("injected required prefab spawn failure")
                end
                return orig(name, ...)
            end
            "#,
        )
        .unwrap();

        let ents_before = sim.host().state().borrow().entities.iter_valid().count();
        let req = vec![HydratedEntity {
            prefab: "pillar_ruins".to_owned(),
            pos: Vec3::new(4.0, 0.0, 0.0),
            save_id: Some(101),
            radius: Some(2.35),
            flags: 0,
            data_lua: None,
            scenario: None,
        }];
        let err = hydrate_loaded_entities(
            sim.host(),
            &req,
            Vec3::ZERO,
            SimPopulationMode::RoiCrop {
                center: Vec3::ZERO,
                radius: 64.0,
            },
        )
        .expect_err("required active gameplay prefab failure must propagate Err without fallback");
        let msg = err.to_string();
        assert!(
            msg.contains("pillar_ruins") && msg.contains("injected required prefab spawn failure"),
            "error should report prefab name and root failure cause, got: {msg}"
        );
        let ents_after = sim.host().state().borrow().entities.iter_valid().count();
        assert_eq!(
            ents_after, ents_before,
            "failed required prefab must not leave behind a fallback CreateEntity record"
        );
    }

    /// Regression for `F-058`: `WorldInput::EmptyFlat` with oversized or zero dimensions MUST
    /// fail cleanly with `Err(SimError::World(_))` instead of panicking inside `WorldMap::new`.
    #[test]
    fn f058_empty_flat_rejects_oversized_and_zero_dimensions_without_panicking() {
        let scripts = Arc::new(ScriptsArchive::from_entries(Default::default()));
        let anims = Arc::new(AnimCatalog::empty());

        for (w, h) in [(1025u32, 1u32), (1, 1025), (0, 16), (16, 0)] {
            let cfg = SimConfig {
                world: WorldInput::EmptyFlat {
                    shard: ShardKind::Surface,
                    width: w,
                    height: h,
                    default_tile: dst_world::world_tiles::GRASS,
                },
                seed: 1,
                ..SimConfig::default()
            };
            let err = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
                .err()
                .unwrap_or_else(|| panic!("EmptyFlat ({w}x{h}) must return Err"));
            assert!(
                matches!(err, SimError::World(_)),
                "EmptyFlat ({w}x{h}) should return SimError::World, got {err:?}"
            );
        }
    }

    /// Regression for `F-032`: strict asset resolution MUST honor `DST_SCRIPTS_ZIP` and
    /// `DST_DATA_DIR`, fail on invalid explicit paths, and refuse synthetic animation fallbacks
    /// when `DST_REQUIRE_LIVE_TESTS=1`.
    #[test]
    fn f032_strict_test_asset_resolution_honors_env_and_refuses_synthetic_fallback() {
        struct OwnedTempDir(PathBuf);
        impl Drop for OwnedTempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let base = std::env::temp_dir();
        let tmp_guard = loop {
            let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cand = base.join(format!("dst_sim_f032_{}_{n}", std::process::id()));
            match std::fs::create_dir(&cand) {
                Ok(()) => break OwnedTempDir(cand),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create unique temp dir {}: {e}", cand.display()),
            }
        };
        let tmp_dir = tmp_guard.0.as_path();
        let fake_zip = tmp_dir.join("env_only_scripts.zip");
        std::fs::write(&fake_zip, b"PK\x05\x06").unwrap();

        // 1. Env-only `DST_SCRIPTS_ZIP` discovery works even with an empty fallback candidate list.
        let found = resolve_scripts_zip_from(Some(fake_zip.as_os_str()), &[], true)
            .expect("valid explicit DST_SCRIPTS_ZIP must succeed");
        assert_eq!(found.as_deref(), Some(fake_zip.as_path()));

        // 2. Invalid explicit `DST_SCRIPTS_ZIP` fails fast even when `require_live == false`.
        let missing_zip = tmp_dir.join("does_not_exist.zip");
        let err_zip = resolve_scripts_zip_from(Some(missing_zip.as_os_str()), &[], false)
            .expect_err("invalid explicit DST_SCRIPTS_ZIP must error");
        assert!(err_zip.contains("DST_SCRIPTS_ZIP"), "got: {err_zip}");

        // 3. Missing scripts archive errors under strict mode and skips cleanly in offline mode.
        assert!(resolve_scripts_zip_from(None, &[], true).is_err());
        assert_eq!(resolve_scripts_zip_from(None, &[], false).unwrap(), None);

        // 4. Invalid or anim-less explicit `DST_DATA_DIR` fails fast even in non-strict mode.
        let err_dir = resolve_anim_catalog_from(Some(tmp_dir.as_os_str()), None, false)
            .expect_err("DST_DATA_DIR without anim/ must error");
        assert!(err_dir.contains("anim/"), "got: {err_dir}");

        // 5. Missing animation data under `require_live == true` MUST refuse synthetic fallback!
        let err_strict = resolve_anim_catalog_from(None, Some(tmp_dir), true)
            .expect_err("strict mode must refuse synthetic anim fallback");
        assert!(
            err_strict.contains("refusing synthetic anim fallback"),
            "got: {err_strict}"
        );

        // 6. Non-strict mode without `DST_DATA_DIR` uses clean-room synthetic fallback.
        let synth = resolve_anim_catalog_from(None, None, false)
            .expect("non-strict mode should allow synthetic fallback");
        assert!(synth.stats().distinct_banks >= 3);
    }

    /// Verifies native GUID-addressed inventory RPCs (`UseItemFromInvTile`, `DropItemFromInvTile`,
    /// `ControllerUseItemOnItemFromInvTile`, `ControllerUseItemOnSceneFromInvTile`) execute real
    /// DST buffered actions (`ADDFUEL`, `UNEQUIP`, equipped `DROP`), enforce arrival-time
    /// visibility/accessibility/busy/eligibility checks (`F-006`), and honor strict asset env vars (`F-032`).
    #[test]
    fn native_v1_inventory_and_controller_use_item_rpcs_and_ownership_guards() {
        let Some(zip_path) =
            find_local_scripts_zip().expect("native SimRpc test scripts.zip resolution failed")
        else {
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = load_test_wilson_anim_catalog()
            .expect("native SimRpc test anim catalog resolution failed");
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Surface,
                width: 32,
                height: 32,
                default_tile: dst_world::world_tiles::GRASS,
            },
            seed: 77,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, scripts, anims).expect("boot native SimRpc test sim");

        let (pg, held_lantern, held_bulb, ground_bulb, ground_lantern, held_carrot, held_rocks): (
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
        ) = sim
            .host()
            .lua()
            .load(
                r#"
                local w = SpawnPrefab("wilson")
                w.Transform:SetPosition(0, 0, 0)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local held_lantern = SpawnPrefab("lantern")
                held_lantern.components.fueled:SetPercent(0.25)
                w.components.inventory:GiveItem(held_lantern)
                w.components.inventory:Equip(held_lantern)

                local bulb = SpawnPrefab("lightbulb")
                bulb.components.stackable:SetStackSize(8)
                w.components.inventory:GiveItem(bulb)

                local carrot = SpawnPrefab("carrot")
                w.components.inventory:GiveItem(carrot)

                local rocks = SpawnPrefab("rocks")
                w.components.inventory:GiveItem(rocks)

                local gbulb = SpawnPrefab("lightbulb")
                gbulb.Transform:SetPosition(12.0, 0, 0)

                local glantern = SpawnPrefab("lantern")
                glantern.components.fueled:SetPercent(0.25)
                glantern.Transform:SetPosition(1.0, 0, 0)

                return w.GUID, held_lantern.GUID, bulb.GUID, gbulb.GUID, glantern.GUID, carrot.GUID, rocks.GUID
                "#,
            )
            .call(())
            .expect("spawn native SimRpc test fixtures");

        sim.set_player_guid(Some(Guid(pg)));
        sim.wake_entity(Guid(pg)).unwrap();
        sim.step_tick().unwrap();

        let fuel_pct = |s: &Simulation, g: u32| -> f64 {
            s.host()
                .lua()
                .load("local e = Ents[...]; return e.components.fueled:GetPercent()")
                .call(g)
                .unwrap()
        };
        let stack_size = |s: &Simulation, g: u32| -> u32 {
            s.host()
                .lua()
                .load("local e = Ents[...]; return (e and e:IsValid() and e.components.stackable) and e.components.stackable:StackSize() or 0")
                .call(g)
                .unwrap()
        };

        // 1. Ownership & compatibility guards: ground bulb, self-refuel, and incompatible rocks
        //    CANNOT refuel held lantern; EAT cannot run on lantern; `cannotdrop` blocks DropItem.
        let before_held = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(ground_bulb),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_rocks),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EAT".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        sim.host()
            .lua()
            .load("Ents[...]:AddTag('cannotdrop')")
            .call::<()>(held_rocks)
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_rocks),
            single: true,
        })
        .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) <= before_held + 1e-6,
            "unheld, self, or incompatible fuel must not refuel held lantern (before={before_held}, after={})",
            fuel_pct(&sim, held_lantern)
        );
        let rocks_still_held: bool = sim
            .host()
            .lua()
            .load("local p, r = Ents[({ ... })[1]], Ents[({ ... })[2]]; return r:IsValid() and r.components.inventoryitem:IsHeldBy(p)")
            .call((pg, held_rocks))
            .unwrap();
        assert!(rocks_still_held, "cannotdrop item must remain held after DropItemFromInvTile");

        // 2. F-006 delayed visibility change: target plunged into pitch darkness before delayed
        //    ControllerUseItemOnSceneFromInvTile arrives MUST be rejected via CanEntitySeeTarget!
        let before_dark_ground = fuel_pct(&sim, ground_lantern);
        let bulb_before_dark = stack_size(&sim, held_bulb);
        let deliver_dark = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_dark,
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_bulb),
                target: Guid(ground_lantern),
            },
        );
        // Before arrival: extinguish Wilson's lantern + drop world ambient to pitch black (0,0,0).
        sim.host()
            .lua()
            .load("local l = Ents[...]; if l.components.machine and l.components.machine:IsOn() then l.components.machine:TurnOff() end")
            .call::<()>(held_lantern)
            .unwrap();
        sim.host().state().borrow_mut().lights.set_ambient_colour(0.0, 0.0, 0.0);
        let dark_light: f64 = sim
            .host()
            .lua()
            .load("local g = Ents[...]; local x, y, z = g.Transform:GetWorldPosition(); return TheSim:GetLightAtPoint(x, y, z)")
            .call(ground_lantern)
            .unwrap();
        assert!(
            dark_light <= 0.05,
            "test fixture ground_lantern must actually be in darkness, got light={dark_light}"
        );
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) <= before_dark_ground + 1e-6,
            "delayed scene ADDFUEL arriving in darkness must be rejected"
        );
        assert_eq!(
            stack_size(&sim, held_bulb),
            bulb_before_dark,
            "rejected dark scene ADDFUEL must not consume lightbulb"
        );
        // Restore daylight for subsequent checks.
        sim.host().state().borrow_mut().lights.set_ambient_colour(1.0, 0.9, 0.62);

        // 3. F-006 delayed busy-state change: player enters `busy` state before delayed EAT and
        //    ADDFUEL arrive -> both MUST be rejected without consuming items!
        let before_busy_fuel = fuel_pct(&sim, held_lantern);
        let deliver_busy = sim.tick() + 2;
        sim.enqueue_rpc(
            deliver_busy,
            SimRpc::UseItemFromInvTile {
                action_name: "EAT".to_owned(),
                item: Guid(held_carrot),
            },
        );
        sim.enqueue_rpc(
            deliver_busy,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.host()
            .lua()
            .load("Ents[...].sg:AddStateTag('busy')")
            .call::<()>(pg)
            .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        let carrot_still_valid: bool = sim
            .host()
            .lua()
            .load("local e = Ents[...]; return e ~= nil and e:IsValid()")
            .call(held_carrot)
            .unwrap();
        assert!(carrot_still_valid, "delayed EAT arriving while busy must not consume carrot");
        assert!(
            fuel_pct(&sim, held_lantern) <= before_busy_fuel + 1e-6,
            "delayed inv ADDFUEL arriving while busy must not refuel lantern"
        );
        sim.host()
            .lua()
            .load("Ents[...].sg:RemoveStateTag('busy')")
            .call::<()>(pg)
            .unwrap();

        // 4. F-006 delayed accessibility change: item dropped before delayed inv-on-inv ADDFUEL
        //    arrives -> MUST be rejected!
        let deliver_drop = sim.tick() + 3;
        let before_drop_fuel = fuel_pct(&sim, held_lantern);
        sim.enqueue_rpc(
            deliver_drop,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_bulb),
            single: false,
        })
        .unwrap();
        for _ in 0..10 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) <= before_drop_fuel + 1e-6,
            "delayed inv ADDFUEL whose fuel item was dropped before arrival must be rejected"
        );
        // Pick the dropped bulb stack back up into Wilson's inventory for valid execution checks.
        sim.host()
            .lua()
            .load("Ents[({ ... })[1]].components.inventory:GiveItem(Ents[({ ... })[2]])")
            .call::<()>((pg, held_bulb))
            .unwrap();

        // 5. Valid ControllerUseItemOnItemFromInvTile: held lightbulb refuels equipped lantern.
        let before_refuel = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_bulb),
        })
        .unwrap();
        for _ in 0..20 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > before_refuel + 0.1,
            "held lightbulb must refuel equipped lantern via ControllerUseItemOnItemFromInvTile (before={before_refuel}, after={})",
            fuel_pct(&sim, held_lantern)
        );

        // 6. Valid ControllerUseItemOnSceneFromInvTile: held lightbulb refuels visible ground_lantern.
        let before_ground = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "ADDFUEL".to_owned(),
            item: Guid(held_bulb),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..25 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > before_ground + 0.1,
            "held lightbulb must refuel visible world lantern via ControllerUseItemOnSceneFromInvTile"
        );

        // 6b. F-018: Wet fuel (`ADDWETFUEL`) succeeds on both inv-on-inv and inv-on-scene, while
        //     delayed dry `ADDFUEL` arriving wet AND delayed wet `ADDWETFUEL` arriving dry are rejected!
        sim.host()
            .lua()
            .load(
                r#"
                local hl, gl, b = Ents[({ ... })[1]], Ents[({ ... })[2]], Ents[({ ... })[3]]
                hl.components.fueled:SetPercent(0.25)
                gl.components.fueled:SetPercent(0.25)
                b:AddTag("wet")
                "#,
            )
            .call::<()>((held_lantern, ground_lantern, held_bulb))
            .unwrap();
        let before_wet_inv = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "ADDWETFUEL".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_bulb),
        })
        .unwrap();
        for _ in 0..20 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > before_wet_inv + 0.05,
            "F-018: wet lightbulb must refuel equipped lantern via ADDWETFUEL"
        );

        let before_wet_scene = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "ADDWETFUEL".to_owned(),
            item: Guid(held_bulb),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..25 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > before_wet_scene + 0.05,
            "F-018: wet lightbulb must refuel world lantern via ADDWETFUEL"
        );

        // Delayed dry ADDFUEL -> source becomes wet before arrival -> MUST be rejected!
        sim.host()
            .lua()
            .load(
                r#"
                local hl, gl, b = Ents[({ ... })[1]], Ents[({ ... })[2]], Ents[({ ... })[3]]
                hl.components.fueled:SetPercent(0.25)
                gl.components.fueled:SetPercent(0.25)
                b:RemoveTag("wet")
                "#,
            )
            .call::<()>((held_lantern, ground_lantern, held_bulb))
            .unwrap();
        let stack_before_dry_to_wet = stack_size(&sim, held_bulb);
        let deliver_wet = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_wet,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.enqueue_rpc(
            deliver_wet,
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name: "ADDFUEL".to_owned(),
                item: Guid(held_bulb),
                target: Guid(ground_lantern),
            },
        );
        sim.host()
            .lua()
            .load("Ents[...]:AddTag('wet')")
            .call::<()>(held_bulb)
            .unwrap();
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        assert_eq!(
            stack_size(&sim, held_bulb),
            stack_before_dry_to_wet,
            "F-018: delayed dry ADDFUEL arriving after source became wet must be rejected"
        );

        // Delayed wet ADDWETFUEL -> source dries before arrival -> MUST be rejected!
        let deliver_dry = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_dry,
            SimRpc::ControllerUseItemOnItemFromInvTile {
                action_name: "ADDWETFUEL".to_owned(),
                item: Guid(held_lantern),
                active_item: Guid(held_bulb),
            },
        );
        sim.enqueue_rpc(
            deliver_dry,
            SimRpc::ControllerUseItemOnSceneFromInvTile {
                action_name: "ADDWETFUEL".to_owned(),
                item: Guid(held_bulb),
                target: Guid(ground_lantern),
            },
        );
        sim.host()
            .lua()
            .load("Ents[...]:RemoveTag('wet')")
            .call::<()>(held_bulb)
            .unwrap();
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        assert_eq!(
            stack_size(&sim, held_bulb),
            stack_before_dry_to_wet,
            "F-018: delayed wet ADDWETFUEL arriving after source dried must be rejected"
        );

        // 6c. F-006: Delayed unequip-before-toggle (`TURNON`/`TURNOFF`) on an equippable machine
        //     (lantern) MUST be rejected when no longer equipped at arrival time!
        sim.host()
            .lua()
            .load(
                r#"
                local l = Ents[...]
                l.components.machine.oncooldown = false
                if not l.components.machine:IsOn() then l.components.machine:TurnOn() end
                "#,
            )
            .call::<()>(held_lantern)
            .unwrap();
        let deliver_toggle = sim.tick() + 3;
        sim.enqueue_rpc(
            deliver_toggle,
            SimRpc::UseItemFromInvTile {
                action_name: "TURNOFF".to_owned(),
                item: Guid(held_lantern),
            },
        );
        sim.enqueue_rpc(
            deliver_toggle + 1,
            SimRpc::UseItemFromInvTile {
                action_name: "TURNON".to_owned(),
                item: Guid(held_lantern),
            },
        );
        // Unequip lantern before delayed TURNOFF/TURNON arrive!
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "UNEQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        for _ in 0..12 {
            sim.step_tick().unwrap();
        }
        let lantern_on_after_unequipped_toggle: bool = sim
            .host()
            .lua()
            .load("return Ents[...].components.machine:IsOn()")
            .call(held_lantern)
            .unwrap();
        assert!(
            !lantern_on_after_unequipped_toggle,
            "F-006: delayed TURNON on unequipped lantern must be rejected"
        );
        // Also verify delayed TURNOFF is rejected on an unequipped equippable machine even if ON!
        sim.host()
            .lua()
            .load(
                r#"
                local l = Ents[...]
                l.components.machine.oncooldown = false
                l.components.machine:TurnOn()
                l.components.machine.oncooldown = false
                "#,
            )
            .call::<()>(held_lantern)
            .unwrap();
        let deliver_off = sim.tick() + 2;
        sim.enqueue_rpc(
            deliver_off,
            SimRpc::UseItemFromInvTile {
                action_name: "TURNOFF".to_owned(),
                item: Guid(held_lantern),
            },
        );
        for _ in 0..8 {
            sim.step_tick().unwrap();
        }
        let still_on_after_unequipped_turnoff: bool = sim
            .host()
            .lua()
            .load("return Ents[...].components.machine:IsOn()")
            .call(held_lantern)
            .unwrap();
        assert!(
            still_on_after_unequipped_turnoff,
            "F-006: delayed TURNOFF on unequipped lantern must be rejected"
        );
        sim.host()
            .lua()
            .load("Ents[...].components.machine:TurnOff()")
            .call::<()>(held_lantern)
            .unwrap();

        // Re-equip lantern and verify F-006 EQUIP guards: protected-slot replacement AND restrictedtag!
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        let axe_guid: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                local p, l = Ents[({ ... })[1]], Ents[({ ... })[2]]
                local axe = SpawnPrefab("axe")
                p.components.inventory:GiveItem(axe)
                l.components.equippable:SetPreventUnequipping(true)
                return axe.GUID
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(axe_guid),
        })
        .unwrap();
        let equipped_guid_1: u32 = sim
            .host()
            .lua()
            .load("local eq = Ents[...].components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS); return eq and eq.GUID or 0")
            .call(pg)
            .unwrap();
        assert_eq!(
            equipped_guid_1, held_lantern,
            "F-006: EQUIP must not replace an equipped item with ShouldPreventUnequipping() == true"
        );

        // Unlock lantern, restrict axe via `restrictedtag`, and verify EQUIP is still rejected.
        sim.host()
            .lua()
            .load(
                r#"
                local l, a = Ents[({ ... })[1]], Ents[({ ... })[2]]
                l.components.equippable:SetPreventUnequipping(false)
                a.components.equippable.restrictedtag = "not_wilson_restricted"
                "#,
            )
            .call::<()>((held_lantern, axe_guid))
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(axe_guid),
        })
        .unwrap();
        let equipped_guid_2: u32 = sim
            .host()
            .lua()
            .load("local eq = Ents[...].components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS); return eq and eq.GUID or 0")
            .call(pg)
            .unwrap();
        assert_eq!(
            equipped_guid_2, held_lantern,
            "F-006: EQUIP must reject items whose restrictedtag the player lacks"
        );

        // 6d. F-060: Build 768999 componentactions.lua:1690-1696,1717-1723 mounted (`is_riding`)
        //     and unmounted heavy-lifting (`is_heavy_lifting`) REPAIR / SEW arrival guards!
        let (sew_guid, heavy_guid): (u32, u32) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, hl_g, gl_g, rocks_g = ...
                local p, hl, gl, rocks = Ents[pg], Ents[hl_g], Ents[gl_g], Ents[rocks_g]
                -- Configure held & ground lanterns as workable+repairable (STONE) and sewable.
                for _, tgt in ipairs({ hl, gl }) do
                    if tgt.components.workable == nil then
                        tgt:AddComponent("workable")
                    end
                    tgt.components.workable:SetMaxWork(10)
                    tgt.components.workable:SetWorkLeft(2)
                    if tgt.components.repairable == nil then
                        tgt:AddComponent("repairable")
                    end
                    tgt.components.repairable.repairmaterial = MATERIALS.STONE
                    tgt.components.repairable:SetWorkRepairable(true)
                    tgt:AddTag("needssewing")
                    tgt.components.fueled:SetPercent(0.25)
                end
                if rocks.components.repairer == nil then
                    rocks:AddComponent("repairer")
                end
                rocks.components.repairer.repairmaterial = MATERIALS.STONE
                rocks.components.repairer.workrepairvalue = 1
                rocks.components.stackable:SetStackSize(6)
                assert(rocks:HasTag("work_stone"), "rocks repairer must carry work_stone tag")
                -- Reuse an axe as a real sewing kit (finiteuses + sewing) so no extra anim clip is needed.
                local sew = SpawnPrefab("axe")
                sew:AddComponent("sewing")
                sew.components.sewing.repair_value = 40
                p.components.inventory:GiveItem(sew)
                -- Heavy body item to toggle authentic `inventory:IsHeavyLifting()`.
                local heavy = SpawnPrefab("armorwood")
                heavy:AddTag("heavy")
                p.components.inventory:GiveItem(heavy)
                return sew.GUID, heavy.GUID
                "#,
            )
            .call((pg, held_lantern, ground_lantern, held_rocks))
            .unwrap();
        let work_left = |s: &Simulation, g: u32| -> f64 {
            s.host()
                .lua()
                .load("return Ents[...].components.workable.workleft")
                .call(g)
                .unwrap()
        };

        // (a) Mounted (`replica.rider:SetRiding(true)`): blocks world REPAIR & world SEW,
        //     but ALLOWS owned held REPAIR & held SEW!
        sim.host()
            .lua()
            .load("Ents[...].replica.rider:SetRiding(true)")
            .call::<()>(pg)
            .unwrap();
        let gl_work_before_mount = work_left(&sim, ground_lantern);
        let gl_fuel_before_mount = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_rocks),
            target: Guid(ground_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "SEW".to_owned(),
            item: Guid(sew_guid),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            (work_left(&sim, ground_lantern) - gl_work_before_mount).abs() < 1e-6,
            "F-060: mounted world REPAIR must be rejected"
        );
        assert!(
            fuel_pct(&sim, ground_lantern) <= gl_fuel_before_mount + 1e-6,
            "F-060: mounted world SEW must be rejected"
        );

        let hl_work_before_mount = work_left(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_rocks),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            work_left(&sim, held_lantern) > hl_work_before_mount + 0.1,
            "F-060: mounted held REPAIR on owned item must succeed"
        );

        let hl_fuel_before_mount_sew = fuel_pct(&sim, held_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "SEW".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(sew_guid),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, held_lantern) > hl_fuel_before_mount_sew + 0.05,
            "F-060: mounted held SEW on owned item must succeed"
        );

        // (b) Unmounted heavy lifting (`!riding && is_heavy_lifting`): blocks REPAIR on BOTH
        //     held and world targets!
        sim.host()
            .lua()
            .load(
                r#"
                local p, h = Ents[({ ... })[1]], Ents[({ ... })[2]]
                p.replica.rider:SetRiding(false)
                p.components.inventory:Equip(h)
                assert(p.replica.inventory:IsHeavyLifting(), "heavy equip must enable IsHeavyLifting()")
                "#,
            )
            .call::<()>((pg, heavy_guid))
            .unwrap();
        let hl_work_before_heavy = work_left(&sim, held_lantern);
        let gl_work_before_heavy = work_left(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnItemFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_lantern),
            active_item: Guid(held_rocks),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_rocks),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..45 {
            sim.step_tick().unwrap();
        }
        assert!(
            (work_left(&sim, held_lantern) - hl_work_before_heavy).abs() < 1e-6,
            "F-060: unmounted heavy-lifting held REPAIR must be rejected"
        );
        assert!(
            (work_left(&sim, ground_lantern) - gl_work_before_heavy).abs() < 1e-6,
            "F-060: unmounted heavy-lifting world REPAIR must be rejected"
        );

        // (c) Positive control: unmounted & not heavy lifting -> world REPAIR & world SEW succeed!
        sim.host()
            .lua()
            .load(
                r#"
                local p = Ents[...]
                local body = p.components.inventory:Unequip(EQUIPSLOTS.BODY)
                if body then p.components.inventory:GiveItem(body) end
                assert(not p.replica.inventory:IsHeavyLifting())
                "#,
            )
            .call::<()>(pg)
            .unwrap();
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "REPAIR".to_owned(),
            item: Guid(held_rocks),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..55 {
            sim.step_tick().unwrap();
        }
        assert!(
            work_left(&sim, ground_lantern) > gl_work_before_heavy + 0.1,
            "F-060: unmounted non-heavy world REPAIR must succeed"
        );
        let gl_fuel_before_sew = fuel_pct(&sim, ground_lantern);
        sim.dispatch_rpc_now(&SimRpc::ControllerUseItemOnSceneFromInvTile {
            action_name: "SEW".to_owned(),
            item: Guid(sew_guid),
            target: Guid(ground_lantern),
        })
        .unwrap();
        for _ in 0..55 {
            sim.step_tick().unwrap();
        }
        assert!(
            fuel_pct(&sim, ground_lantern) > gl_fuel_before_sew + 0.05,
            "F-060: unmounted non-heavy world SEW must succeed"
        );

        // 7. UseItemFromInvTile UNEQUIP moves equipped lantern into itemslots (not limbo), then
        //    EQUIP re-equips it, and DropItemFromInvTile cleanly drops the equipped lantern.
        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "UNEQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        let (hands_after_unequip, still_held): (bool, bool) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, lg = ...
                local p, l = Ents[pg], Ents[lg]
                return p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) ~= nil,
                       l.components.inventoryitem:IsHeldBy(p)
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        assert!(!hands_after_unequip, "UNEQUIP must clear hands slot");
        assert!(still_held, "UNEQUIP must place lantern back into inventory (not lose it)");

        sim.dispatch_rpc_now(&SimRpc::UseItemFromInvTile {
            action_name: "EQUIP".to_owned(),
            item: Guid(held_lantern),
        })
        .unwrap();
        sim.dispatch_rpc_now(&SimRpc::DropItemFromInvTile {
            item: Guid(held_lantern),
            single: true,
        })
        .unwrap();
        let (hands_after_drop, in_limbo, is_held): (bool, bool, bool) = sim
            .host()
            .lua()
            .load(
                r#"
                local pg, lg = ...
                local p, l = Ents[pg], Ents[lg]
                return p.components.inventory:GetEquippedItem(EQUIPSLOTS.HANDS) ~= nil,
                       l:IsInLimbo(),
                       l.components.inventoryitem:IsHeldBy(p)
                "#,
            )
            .call((pg, held_lantern))
            .unwrap();
        assert!(!hands_after_drop, "DropItemFromInvTile must unequip dropped hands item");
        assert!(!in_limbo && !is_held, "dropped lantern must land cleanly in the world");
    }

    /// Regression test: igniting a Slurtle or Snurtle (e.g. with Wilson's torch) triggers
    /// `slurtle.lua`'s `OnExplodeFn` -> `SpawnPrefab("explode_small_slurtle")`. Previously,
    /// `explode_small_slurtle` was missing from `PREFAB_FILE_ALIASES`, causing a nil-index
    /// crash if a Slurtle exploded before `explode_small.lua` was loaded by anything else.
    #[test]
    fn slurtle_ignition_explosion_spawns_explode_small_slurtle_without_error() {
        let Some(zip_path) =
            find_local_scripts_zip().expect("slurtle explosion test scripts.zip resolution failed")
        else {
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = if std::env::var_os("DST_DATA_DIR").is_some_and(|dir| !dir.is_empty())
            || require_live_tests()
        {
            load_test_wilson_anim_catalog()
                .expect("slurtle explosion test anim catalog resolution failed")
        } else {
            build_synthetic_anim_catalog_with_banks(ROSTER_ANIM_BANKS)
        };
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Caves,
                width: 32,
                height: 32,
                default_tile: dst_world::world_tiles::CAVE,
            },
            seed: 91,
            ..SimConfig::default()
        };
        let mut sim = Simulation::new(cfg, Arc::clone(&scripts), Arc::clone(&anims))
            .expect("boot slurtle explosion sim");

        let (slurtle_guid, wilson_guid): (u32, u32) = sim
            .host()
            .lua()
            .load(
                r#"
                -- Verify explode_small.lua is not yet loaded before the Slurtle explodes.
                assert(Prefabs["explode_small_slurtle"] == nil, "explode_small_slurtle should load lazily")
                assert(Prefabs["explode_small"] == nil, "explode_small must not be preloaded before slurtle test")

                local w = SpawnPrefab("wilson")
                w.Transform:SetPosition(0, 0, 0)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local s = SpawnPrefab("slurtle")
                s.Transform:SetPosition(6, 0, 0)
                s.components.burnable:Ignite(true, w, w)

                return s.GUID, w.GUID
                "#,
            )
            .call(())
            .expect("spawn and ignite slurtle");

        // Ignite only the slurtle first so nothing else can load explode_small.lua beforehand.
        // Slurtle uses MakeMediumBurnableCharacter (8s / 240 ticks); allow up to 400 ticks.
        let mut slurtle_exploded = false;
        for _ in 0..400 {
            sim.step_tick()
                .expect("tick during slurtle ignition must not error");
            let s_valid: bool = sim
                .host()
                .lua()
                .load("local sg = ...; return Ents[sg] ~= nil and Ents[sg]:IsValid()")
                .call(slurtle_guid)
                .unwrap();
            if !s_valid {
                slurtle_exploded = true;
                break;
            }
        }
        assert!(slurtle_exploded, "ignited slurtle must explode within 400 ticks");

        // Also verify slurtleslime explosion and sibling aliases in explode_small.lua.
        let slime_guid: u32 = sim
            .host()
            .lua()
            .load(
                r#"
                local wg = ...
                local w = Ents[wg]
                local slime = SpawnPrefab("slurtleslime")
                slime.Transform:SetPosition(-6, 0, 0)
                slime.components.burnable:Ignite(true, w, w)
                return slime.GUID
                "#,
            )
            .call(wilson_guid)
            .expect("spawn and ignite slurtleslime");

        let mut slime_exploded = false;
        for _ in 0..200 {
            sim.step_tick()
                .expect("tick during slurtleslime ignition must not error");
            let slime_valid: bool = sim
                .host()
                .lua()
                .load("local mg = ...; return Ents[mg] ~= nil and Ents[mg]:IsValid()")
                .call(slime_guid)
                .unwrap();
            if !slime_valid {
                slime_exploded = true;
                break;
            }
        }
        assert!(slime_exploded, "ignited slurtleslime must explode within 200 ticks");

        // Independently verify every added explode_small.lua alias cold-loads in a fresh VM
        // (before anything else has populated Prefabs["explode_small"]).
        for alias in [
            "explode_small_slurtle",
            "explode_small_slurtlehole",
            "explode_reskin",
            "explode_firecrackers",
            "slingshotammo_gunpowder_explode",
        ] {
            let fresh_cfg = SimConfig {
                world: WorldInput::EmptyFlat {
                    shard: ShardKind::Caves,
                    width: 16,
                    height: 16,
                    default_tile: dst_world::world_tiles::CAVE,
                },
                seed: 91,
                ..SimConfig::default()
            };
            let fresh_sim = Simulation::new(fresh_cfg, Arc::clone(&scripts), Arc::clone(&anims))
                .expect("boot fresh sim for cold-load alias check");
            let (exists, spawned): (bool, bool) = fresh_sim
                .host()
                .lua()
                .load(
                    r#"
                    local alias = ...
                    assert(Prefabs[alias] == nil, alias .. " must be unloaded before cold-load check")
                    assert(Prefabs["explode_small"] == nil, "explode_small must be unloaded before cold-load check")
                    local ok_exists = PrefabExists(alias)
                    local ent = SpawnPrefab(alias)
                    return ok_exists, ent ~= nil and ent:IsValid()
                    "#,
                )
                .call(alias)
                .unwrap_or_else(|e| panic!("cold-load check for {alias} failed: {e}"));
            assert!(exists, "{alias} must resolve via PREFAB_FILE_ALIASES on cold load");
            assert!(spawned, "SpawnPrefab({alias}) must return a valid entity on cold load");
        }

        // Independently verify every added wormlight.lua alias cold-loads in a fresh VM
        // (before anything else has populated Prefabs["wormlight"]).
        for alias in [
            "wormlight_lesser",
            "wormlight_light",
            "wormlight_light_lesser",
            "wormlight_light_greater",
            "wormlight_light_fx",
            "wormlight_light_fx_lesser",
            "wormlight_light_fx_greater",
        ] {
            let fresh_cfg = SimConfig {
                world: WorldInput::EmptyFlat {
                    shard: ShardKind::Caves,
                    width: 16,
                    height: 16,
                    default_tile: dst_world::world_tiles::CAVE,
                },
                seed: 91,
                ..SimConfig::default()
            };
            let fresh_sim = Simulation::new(fresh_cfg, Arc::clone(&scripts), Arc::clone(&anims))
                .expect("boot fresh sim for wormlight cold-load alias check");
            let (exists, spawned): (bool, bool) = fresh_sim
                .host()
                .lua()
                .load(
                    r#"
                    local alias = ...
                    assert(Prefabs[alias] == nil, alias .. " must be unloaded before cold-load check")
                    assert(Prefabs["wormlight"] == nil, "wormlight must be unloaded before cold-load check")
                    local ok_exists = PrefabExists(alias)
                    local ent = SpawnPrefab(alias)
                    return ok_exists, ent ~= nil and ent:IsValid()
                    "#,
                )
                .call(alias)
                .unwrap_or_else(|e| panic!("cold-load check for {alias} failed: {e}"));
            assert!(exists, "{alias} must resolve via PREFAB_FILE_ALIASES on cold load");
            assert!(spawned, "SpawnPrefab({alias}) must return a valid entity on cold load");
        }
    }

    /// Regression test (F-002): replay capture must retain primary `sporecloud` hazards despite
    /// their `FX` tag, exclude `sporecloud_overlay`, and mark `spore_moon` with `HAZARD` plus
    /// `ATTACKING` strictly during `rumble` and `explode`.
    #[test]
    fn replay_capture_flags_spore_moon_and_primary_sporecloud_hazards() {
        let Some(zip_path) =
            find_local_scripts_zip().expect("replay hazard test scripts.zip resolution failed")
        else {
            return;
        };
        let scripts = Arc::new(ScriptsArchive::load_zip(&zip_path).unwrap());
        let anims = if std::env::var_os("DST_DATA_DIR").is_some_and(|dir| !dir.is_empty())
            || require_live_tests()
        {
            load_test_wilson_anim_catalog()
                .expect("replay hazard test anim catalog resolution failed")
        } else {
            build_synthetic_anim_catalog_with_banks(ROSTER_ANIM_BANKS)
        };
        let cfg = SimConfig {
            world: WorldInput::EmptyFlat {
                shard: ShardKind::Caves,
                width: 32,
                height: 32,
                default_tile: dst_world::world_tiles::CAVE,
            },
            seed: 93,
            ..SimConfig::default()
        };
        let sim = Simulation::new(cfg, scripts, anims).expect("boot replay hazard sim");

        let (player_guid, spore_guid, cloud_guid): (u32, u32, u32) = sim
            .host()
            .lua()
            .load(
                r#"
                local w = SpawnPrefab("wilson")
                w.Transform:SetPosition(0, 0, 0)
                table.insert(AllPlayers, w)
                ThePlayer = w

                local sp = SpawnPrefab("spore_moon")
                sp.Transform:SetPosition(8, 0, 0)
                sp.sg:GoToState("idle")

                local cloud = SpawnPrefab("sporecloud")
                cloud.Transform:SetPosition(-8, 0, 0)
                -- Also spawn a standalone overlay to verify overlay FX remains excluded.
                local overlay = SpawnPrefab("sporecloud_overlay")
                overlay.Transform:SetPosition(-8, 0, 1)

                return w.GUID, sp.GUID, cloud.GUID
                "#,
            )
            .call(())
            .expect("spawn wilson, spore_moon, sporecloud, and sporecloud_overlay");

        let frame_idle = crate::replay_bridge::capture_frame(
            sim.host(),
            Some(Guid(player_guid)),
            Vec::new(),
            Vec::new(),
        )
        .expect("capture idle frame");

        let cloud_ent = frame_idle
            .entities
            .iter()
            .find(|e| e.guid == Guid(cloud_guid))
            .expect("primary FX-tagged sporecloud must be captured in replay frame");
        assert_ne!(
            cloud_ent.flags & dst_replay::entity_flags::HAZARD,
            0,
            "primary sporecloud must carry entity_flags::HAZARD"
        );
        assert!(
            !frame_idle
                .entities
                .iter()
                .any(|e| e.prefab == "sporecloud_overlay"),
            "sporecloud_overlay must remain excluded from replay frames"
        );

        let sp_idle = frame_idle
            .entities
            .iter()
            .find(|e| e.guid == Guid(spore_guid))
            .expect("spore_moon must be captured");
        assert_ne!(
            sp_idle.flags & dst_replay::entity_flags::HAZARD,
            0,
            "spore_moon must carry entity_flags::HAZARD"
        );
        assert_eq!(
            sp_idle.flags & dst_replay::entity_flags::ATTACKING,
            0,
            "idle spore_moon must not carry entity_flags::ATTACKING"
        );

        for (sg_state, expected_anim) in [("pre_pop", "rumble"), ("pop", "explode")] {
            sim.host()
                .lua()
                .load("local g, st = ...; Ents[g].sg:GoToState(st)")
                .call::<()>((spore_guid, sg_state))
                .unwrap();
            let frame = crate::replay_bridge::capture_frame(
                sim.host(),
                Some(Guid(player_guid)),
                Vec::new(),
                Vec::new(),
            )
            .expect("capture arming/popping frame");
            let sp = frame
                .entities
                .iter()
                .find(|e| e.guid == Guid(spore_guid))
                .expect("spore_moon must remain captured while arming/popping");
            assert_eq!(sp.anim, expected_anim);
            assert_ne!(
                sp.flags & dst_replay::entity_flags::ATTACKING,
                0,
                "spore_moon in {sg_state} ({expected_anim}) must carry entity_flags::ATTACKING"
            );
        }
    }
}
