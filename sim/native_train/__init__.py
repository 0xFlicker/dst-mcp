"""Wilson training for the locked, client-visible DST Native RL v1 contract.

Build with `cargo build --release --offline -p dst-rl` in sim/dst-rust-sim.
From the repository root run `python -m sim.native_train.truth_gate`, then
`python -m sim.native_train.ppo --help`. No game assets are bundled.
"""

SCHEMA_VERSION = "dst_native_v1"
OBS_SPEC = (1, 9, 9, 73, 32, 32, 32, 32, 24, 8, 2313, 120, 2250)
MOVES, VERBS = OBS_SPEC[1:3]
OBS, IDS, MASKS = OBS_SPEC[-3:]
PRIV_OBS = 16 + 32 * 16
SELF_END, INV_END, ENT_END, REC_END = 73, 1097, 2121, OBS
VERB_NAMES = (
    "NONE", "WORLD_PRIMARY", "WORLD_SECONDARY", "INV_EQUIP", "INV_USE",
    "INV_DROP", "INV_APPLY_INV", "INV_APPLY_WORLD", "CRAFT",
)
MOVE_VERBS = (0, 3, 5)
MASK_MOVE_SL = slice(0, 9)
MASK_VERB_SL = slice(9, 18)
ARG_SLICES = (
    slice(18, 50), slice(50, 82), slice(82, 114), slice(114, 146),
    slice(146, 178), slice(178, 1202), slice(1202, 2226), slice(2226, 2250),
)
