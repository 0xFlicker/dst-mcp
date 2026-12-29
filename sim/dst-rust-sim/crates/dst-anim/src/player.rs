use dst_core::{klei_hash, Vec3};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::catalog::AnimCatalog;
use crate::error::AnimError;
use crate::facing::{BillboardBasis, Facing, FacingModel, DEFAULT_CAMERA_HEADING_DEG};

/// Single-precision completion tolerance so 44f / 74f `f32` sums (`sum(N * dt32)` vs `f32(N/30)`)
/// never underflow by `1e-7` and add an artificial extra tick (verified against live 44f `jump_atk_pre`).
const COMPLETION_EPS_SECS: f32 = 1e-5;

/// Events emitted by `AnimState::step` during engine Step 6 (after Lua `Update`, before `PostUpdate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AnimEventKind {
    AnimOver,
    AnimQueueOver,
}

impl AnimEventKind {
    #[inline]
    pub const fn as_lua_event(self) -> &'static str {
        match self {
            Self::AnimOver => "animover",
            Self::AnimQueueOver => "animqueueover",
        }
    }
}

/// One queued clip appended via `AnimState:PushAnimation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedClip {
    pub anim_hash: u32,
    pub looping: bool,
}

/// Structured record captured when an [`AnimState`] attempts to advance a clip that cannot be
/// resolved in the active [`AnimCatalog`] (without fabricating completion events).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingClip {
    pub bank_hash: u32,
    pub bank_name: Option<String>,
    pub anim_hash: u32,
    pub anim_name: Option<String>,
    pub facing: Facing,
    pub scenario: String,
}

/// Deterministic, `Clone`-friendly per-entity virtual `AnimState` component matching live
/// macOS DST build `768999` `nullrenderer` semantics (`docs/research/LIVE_DST_MEASUREMENTS.md` §6).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnimState {
    pub bank_hash: u32,
    #[serde(default)]
    pub bank_name: String,
    pub build_hash: u32,
    pub build_name: String,
    pub skin_build_hash: u32,
    pub skin_build_name: String,
    pub current_anim_hash: u32,
    #[serde(default)]
    pub current_anim_name: String,
    pub current_looping: bool,
    pub queue: SmallVec<[QueuedClip; 3]>,
    /// Elapsed clip playhead in seconds (or raw `pct` directly when `percent_mode == true`).
    pub time_secs: f32,
    pub percent_mode: bool,
    pub delta_time_mult: f32,
    pub paused: bool,
    pub anim_done: bool,
    pub animate_while_paused: bool,
    pub facing: Facing,
    pub layer: u8,
    pub sort_order: i32,
    pub inherits_sort_key: bool,
    pub scale: [f32; 3],
    pub mult_colour: [f32; 4],
    pub add_colour: [f32; 4],
    pub hue: f32,
    pub saturation: f32,
    pub brightness: f32,
    pub manual_bb: Option<[f32; 4]>,
    pub override_builds: SmallVec<[u32; 2]>,
    /// `symbol_hash` -> `(override_build_name, override_symbol_name)`
    pub symbol_overrides: FxHashMap<u32, (String, String)>,
    pub symbol_mult_colours: FxHashMap<u32, [f32; 4]>,
    pub symbol_add_colours: FxHashMap<u32, [f32; 4]>,
    /// Most recent unresolved clip encountered during playback advancement (never synthesized
    /// into fake `animover` / `animqueueover` events).
    #[serde(default)]
    pub last_missing_clip: Option<MissingClip>,
}

impl Default for AnimState {
    fn default() -> Self {
        Self::new()
    }
}

impl AnimState {
    pub fn new() -> Self {
        Self {
            bank_hash: 0,
            bank_name: String::new(),
            build_hash: 0,
            build_name: String::new(),
            skin_build_hash: 0,
            skin_build_name: String::new(),
            current_anim_hash: 0,
            current_anim_name: String::new(),
            current_looping: false,
            queue: SmallVec::new(),
            time_secs: 0.0,
            percent_mode: false,
            delta_time_mult: 1.0,
            paused: false,
            anim_done: false,
            animate_while_paused: false,
            facing: Facing::None,
            layer: 6, // LAYER_WORLD
            sort_order: 0,
            inherits_sort_key: false,
            scale: [1.0, 1.0, 1.0],
            mult_colour: [1.0, 1.0, 1.0, 1.0],
            add_colour: [0.0, 0.0, 0.0, 0.0],
            hue: 0.0,
            saturation: 1.0,
            brightness: 1.0,
            manual_bb: None,
            override_builds: SmallVec::new(),
            symbol_overrides: FxHashMap::default(),
            symbol_mult_colours: FxHashMap::default(),
            symbol_add_colours: FxHashMap::default(),
            last_missing_clip: None,
        }
    }

    #[inline]
    pub fn set_bank(&mut self, bank_hash: u32) {
        if self.bank_hash != bank_hash {
            self.bank_name.clear();
        }
        self.bank_hash = bank_hash;
        self.last_missing_clip = None;
    }

    #[inline]
    pub fn set_bank_name(&mut self, bank_name: &str) {
        self.bank_hash = klei_hash(bank_name);
        self.bank_name.clear();
        self.bank_name.push_str(bank_name);
        self.last_missing_clip = None;
    }

    #[inline]
    pub fn bank_hash(&self) -> u32 {
        self.bank_hash
    }

    #[inline]
    pub fn set_build(&mut self, build_hash: u32, build_name: String) {
        self.build_hash = build_hash;
        self.build_name = build_name;
    }

    #[inline]
    pub fn get_build(&self) -> &str {
        &self.build_name
    }

    #[inline]
    pub fn set_skin(&mut self, skin_build: String) {
        self.skin_build_hash = klei_hash(&skin_build);
        self.skin_build_name = skin_build;
    }

    #[inline]
    pub fn get_skin_build(&self) -> &str {
        &self.skin_build_name
    }

    #[inline]
    pub fn is_skin_build(&self, build: &str) -> bool {
        !self.skin_build_name.is_empty() && klei_hash(build) == self.skin_build_hash
    }

    /// Clears the clip queue and starts `anim_hash` from frame 0 (`t = 0.0`, `anim_done = false`,
    /// `paused = false`).
    pub fn play_animation(&mut self, anim_hash: u32, looping: bool) {
        self.queue.clear();
        self.current_anim_hash = anim_hash;
        self.current_anim_name.clear();
        self.current_looping = looping;
        self.time_secs = 0.0;
        self.percent_mode = false;
        self.paused = false;
        self.anim_done = false;
        self.last_missing_clip = None;
    }

    /// Clears the clip queue and starts `anim_name` from frame 0, preserving the clip name for
    /// structured missing-clip diagnostics.
    pub fn play_animation_name(&mut self, anim_name: &str, looping: bool) {
        self.play_animation(klei_hash(anim_name), looping);
        self.current_anim_name.push_str(anim_name);
    }

    /// Atomic `SetBank` + `PlayAnimation(anim, false)`.
    #[inline]
    pub fn set_bank_and_play_animation(&mut self, bank_hash: u32, anim_hash: u32) {
        self.set_bank(bank_hash);
        self.play_animation(anim_hash, false);
    }

    /// Appends `anim_hash` to the playback queue. If no animation is active (or a non-looping
    /// animation has already finished), starts playing immediately on the next step (or
    /// immediately if no clip is set).
    pub fn push_animation(&mut self, anim_hash: u32, looping: bool) {
        if self.current_anim_hash == 0 {
            self.play_animation(anim_hash, looping);
            return;
        }
        self.queue.push(QueuedClip { anim_hash, looping });
    }

    /// Seeks playhead to 0-indexed `frame` (`t = frame / frame_rate`).
    pub fn set_frame(&mut self, catalog: &AnimCatalog, frame: i32) {
        self.percent_mode = false;
        if let Some(clip) = catalog.resolve_clip(self.bank_hash, self.current_anim_hash, self.facing)
        {
            let clamped = frame.clamp(0, clip.num_frames.saturating_sub(1) as i32) as f32;
            self.time_secs = if clip.frame_rate > 0.0 {
                clamped / clip.frame_rate
            } else {
                0.0
            };
        } else {
            self.time_secs = (frame.max(0) as f32) / 30.0;
        }
    }

    /// Seeks playhead to `time_secs` seconds.
    #[inline]
    pub fn set_time(&mut self, time_secs: f32) {
        self.percent_mode = false;
        self.time_secs = time_secs.max(0.0);
    }

    /// Live-verified `AnimState:SetPercent(anim, pct)` (`#17` §6.2):
    /// switches clip, clears queue, freezes playback permanently (`paused = true`, `anim_done = true`),
    /// never fires `animover` (even at `pct = 1.0`), and stores raw `pct` so
    /// `get_current_animation_time()` returns `pct` directly!
    pub fn set_percent(&mut self, anim_hash: u32, pct: f32) {
        self.queue.clear();
        self.current_anim_hash = anim_hash;
        self.current_anim_name.clear();
        self.current_looping = false;
        self.percent_mode = true;
        self.time_secs = pct.clamp(0.0, 1.0);
        self.paused = true;
        self.anim_done = true;
        self.last_missing_clip = None;
    }

    /// Sets playback speed multiplier. Does NOT alter `get_current_animation_length()` (`#17` §6.2).
    #[inline]
    pub fn set_delta_time_multiplier(&mut self, mult: f32) {
        self.delta_time_mult = if mult.is_finite() {
            mult.max(0.0)
        } else {
            0.0
        };
    }

    /// Immediately advances playhead by `dt` seconds.
    /// Does not emit fabricated completion events when a clip cannot be resolved; check
    /// [`AnimState::last_missing_clip`] or call [`AnimState::try_fast_forward`] for strict errors.
    pub fn fast_forward(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        out_events: &mut Vec<AnimEventKind>,
    ) {
        let _ = self.try_fast_forward(catalog, dt, out_events);
    }

    /// Strict variant of [`AnimState::fast_forward`] returning [`AnimError::MissingClip`] if the
    /// active (or softstopped queued) clip is absent from `catalog`.
    pub fn try_fast_forward(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        out_events: &mut Vec<AnimEventKind>,
    ) -> Result<(), AnimError> {
        if !dt.is_finite() || dt <= 0.0 || self.current_anim_hash == 0 {
            return Ok(());
        }
        self.advance_internal(catalog, dt, "fast_forward", out_events)
    }

    /// Returns the most recent unresolved clip encountered during playback advancement, if any.
    #[inline]
    pub fn last_missing_clip(&self) -> Option<&MissingClip> {
        self.last_missing_clip.as_ref()
    }

    /// Takes and clears the most recent unresolved clip record, if any.
    #[inline]
    pub fn take_last_missing_clip(&mut self) -> Option<MissingClip> {
        self.last_missing_clip.take()
    }

    #[inline]
    pub fn pause(&mut self) {
        self.paused = true;
    }

    #[inline]
    pub fn resume(&mut self) {
        self.paused = false;
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    #[inline]
    pub fn set_animate_while_paused(&mut self, enabled: bool) {
        self.animate_while_paused = enabled;
    }

    /// Updates directional facing from entity world rotation using default dedicated-server camera
    /// heading (`45.0°`).
    #[inline]
    pub fn update_facing(&mut self, yaw_deg: f32, model: FacingModel) {
        self.facing = Facing::from_rotation_deg(yaw_deg, DEFAULT_CAMERA_HEADING_DEG, model);
    }

    #[inline]
    pub fn update_facing_with_camera(
        &mut self,
        yaw_deg: f32,
        camera_heading_deg: f32,
        model: FacingModel,
    ) {
        self.facing = Facing::from_rotation_deg(yaw_deg, camera_heading_deg, model);
    }

    #[inline]
    pub fn current_facing(&self) -> Facing {
        self.facing
    }

    #[inline]
    pub fn is_current_animation(&self, anim_hash: u32) -> bool {
        self.current_anim_hash == anim_hash
    }

    #[inline]
    pub fn current_animation_hash(&self) -> u32 {
        self.current_anim_hash
    }

    #[inline]
    pub fn anim_done(&self) -> bool {
        self.anim_done
    }

    /// Returns unscaled `num_frames / frame_rate` in seconds (live-verified `#17`: unaffected by
    /// `delta_time_mult`).
    pub fn get_current_animation_length(&self, catalog: &AnimCatalog) -> f32 {
        catalog
            .resolve_clip(self.bank_hash, self.current_anim_hash, self.facing)
            .map_or(0.0, |c| c.length_secs())
    }

    /// Returns elapsed seconds (or raw `pct` directly after `set_percent`, live-verified `#17`).
    #[inline]
    pub fn get_current_animation_time(&self) -> f32 {
        self.time_secs
    }

    /// Returns 0-indexed current frame clamped to `[0, num_frames - 1]`.
    pub fn get_current_animation_frame(&self, catalog: &AnimCatalog) -> i32 {
        let Some(clip) = catalog.resolve_clip(self.bank_hash, self.current_anim_hash, self.facing)
        else {
            return 0;
        };
        if clip.num_frames == 0 {
            return 0;
        }
        let max_frame = (clip.num_frames - 1) as i32;
        if self.percent_mode {
            return ((self.time_secs * max_frame as f32).floor() as i32).clamp(0, max_frame);
        }
        if self.anim_done && !self.current_looping {
            return max_frame;
        }
        let f = (self.time_secs * clip.frame_rate + 1e-4).floor() as i32;
        f.clamp(0, max_frame)
    }

    /// Returns total frame count for the active facing-resolved clip.
    pub fn get_current_animation_num_frames(&self, catalog: &AnimCatalog) -> i32 {
        catalog
            .resolve_clip(self.bank_hash, self.current_anim_hash, self.facing)
            .map_or(0, |c| c.num_frames as i32)
    }

    // --- Symbol / Build / Geometry helpers ---

    pub fn add_override_build(&mut self, build_hash: u32) {
        if !self.override_builds.contains(&build_hash) {
            self.override_builds.push(build_hash);
        }
    }

    pub fn clear_override_build(&mut self, build_hash: u32) {
        self.override_builds.retain(|b| *b != build_hash);
    }

    pub fn override_symbol(
        &mut self,
        symbol_hash: u32,
        override_build: String,
        override_symbol: String,
    ) {
        self.symbol_overrides
            .insert(symbol_hash, (override_build, override_symbol));
    }

    pub fn clear_override_symbol(&mut self, symbol_hash: u32) {
        self.symbol_overrides.remove(&symbol_hash);
    }

    pub fn clear_all_override_symbols(&mut self) {
        self.symbol_overrides.clear();
    }

    pub fn get_symbol_override(&self, symbol_hash: u32) -> Option<(&str, &str)> {
        self.symbol_overrides
            .get(&symbol_hash)
            .map(|(b, s)| (b.as_str(), s.as_str()))
    }

    pub fn is_symbol_overridden(&self, symbol_hash: u32) -> bool {
        self.symbol_overrides.contains_key(&symbol_hash)
    }

    pub fn build_has_symbol(&self, catalog: &AnimCatalog, symbol_hash: u32) -> bool {
        if catalog.build_has_symbol(self.build_hash, symbol_hash) {
            return true;
        }
        if self.skin_build_hash != 0 && catalog.build_has_symbol(self.skin_build_hash, symbol_hash) {
            return true;
        }
        self.override_builds
            .iter()
            .any(|&b| catalog.build_has_symbol(b, symbol_hash))
    }

    pub fn compare_symbol_builds(&self, symbol_hash: u32, target_build: &str) -> bool {
        let target_hash = klei_hash(target_build);
        if let Some((ov_build, _)) = self.symbol_overrides.get(&symbol_hash) {
            return klei_hash(ov_build) == target_hash;
        }
        self.build_hash == target_hash
    }

    /// Returns `[x1, y1, x2, y2]` in world units (`1/150` art-pixel scale or `manual_bb`).
    pub fn get_visual_bb(&self, catalog: &AnimCatalog) -> Option<[f32; 4]> {
        if let Some(bb) = self.manual_bb {
            return Some(bb);
        }
        let frame = self.get_current_animation_frame(catalog).max(0) as u32;
        catalog.visual_bb(
            self.bank_hash,
            self.current_anim_hash,
            self.facing,
            frame,
            self.scale,
        )
    }

    /// Strict variant of [`AnimState::get_symbol_position`] surfacing lazy archive/parse errors.
    pub fn try_get_symbol_position(
        &self,
        catalog: &AnimCatalog,
        symbol_hash: u32,
        world_pos: Vec3,
        local_offset: Vec3,
    ) -> Result<Option<Vec3>, AnimError> {
        self.try_get_symbol_position_with_basis(
            catalog,
            symbol_hash,
            world_pos,
            local_offset,
            &BillboardBasis::default_server(),
        )
    }

    /// Strict variant of [`AnimState::get_symbol_position_with_basis`] surfacing lazy archive/parse errors.
    pub fn try_get_symbol_position_with_basis(
        &self,
        catalog: &AnimCatalog,
        symbol_hash: u32,
        world_pos: Vec3,
        local_offset: Vec3,
        basis: &BillboardBasis,
    ) -> Result<Option<Vec3>, AnimError> {
        let frame = self.get_current_animation_frame(catalog).max(0) as u32;
        catalog.try_symbol_world_position(
            self.bank_hash,
            self.current_anim_hash,
            self.facing,
            frame,
            symbol_hash,
            world_pos,
            self.scale,
            local_offset,
            basis,
        )
    }

    /// Computes world `(x, y, z)` for `AnimState:GetSymbolPosition(sym, ox, oy, oz)` using
    /// the server default `BillboardBasis` (`heading=45°`, `pitch=42.857°`, `1/150` scale).
    pub fn get_symbol_position(
        &self,
        catalog: &AnimCatalog,
        symbol_hash: u32,
        world_pos: Vec3,
        local_offset: Vec3,
    ) -> Option<Vec3> {
        self.try_get_symbol_position(catalog, symbol_hash, world_pos, local_offset)
            .ok()
            .flatten()
    }

    pub fn get_symbol_position_with_basis(
        &self,
        catalog: &AnimCatalog,
        symbol_hash: u32,
        world_pos: Vec3,
        local_offset: Vec3,
        basis: &BillboardBasis,
    ) -> Option<Vec3> {
        self.try_get_symbol_position_with_basis(
            catalog,
            symbol_hash,
            world_pos,
            local_offset,
            basis,
        )
        .ok()
        .flatten()
    }

    // --- Core Step State Machine ---

    /// Advances playback by `dt` (typically `TICK_DT_F32`) during Engine Step 6
    /// (after Lua `Update`, before `PostUpdate`).
    ///
    /// Live-verified rules (`docs/research/LIVE_DST_MEASUREMENTS.md` §6):
    /// 1. Paused or `percent_mode` animations do not advance or emit events.
    /// 2. Softstop on latched looping clip (or already-finished non-looping clip): if `anim_done`
    ///    is already `true` and `queue` is non-empty, pops the queued clip immediately (`t=0, f=0,
    ///    anim_done=false`) without advancing it on this step (matching live `+11 Push("gore") ->
    ///    +12 gore f=0 -> +29 DIR`).
    /// 3. Missing/unresolved clips NEVER fabricate `AnimOver`/`AnimQueueOver` events or pop the
    ///    queue; they leave playback state unchanged and record [`AnimState::last_missing_clip`].
    ///    Use [`AnimState::try_step`] to receive [`AnimError::MissingClip`] directly.
    /// 4. Advancing `t += dt * delta_time_mult`: when `t + 1e-5 >= length`:
    ///    - Queue non-empty: pops next clip (`t=0, f=0, anim_done=false`) **before** emitting
    ///      `AnimEventKind::AnimOver` (no `AnimQueueOver`; 0 lost transition ticks).
    ///    - Looping with empty queue: wraps `t = 0.0`, **latches `anim_done = true`**, emits
    ///      `AnimEventKind::AnimOver`.
    ///    - Non-looping with empty queue: clamps `t = length`, sets `anim_done = true`, emits
    ///      **both** `AnimEventKind::AnimOver` and `AnimEventKind::AnimQueueOver`.
    pub fn step(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        out_events: &mut Vec<AnimEventKind>,
    ) {
        let _ = self.try_step(catalog, dt, out_events);
    }

    /// Strict variant of [`AnimState::step`] returning [`AnimError::MissingClip`] if the active
    /// (or softstopped queued) clip cannot be resolved in `catalog`.
    pub fn try_step(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        out_events: &mut Vec<AnimEventKind>,
    ) -> Result<(), AnimError> {
        if self.paused
            || self.percent_mode
            || self.current_anim_hash == 0
            || !dt.is_finite()
            || dt <= 0.0
        {
            return Ok(());
        }
        self.advance_internal(catalog, dt, "step", out_events)
    }

    /// Sleep- and server-pause-aware wrapper around [`AnimState::step`].
    /// Live-verified (`#17` §6.2): sleeping entities (`OnEntitySleep`) pause `AnimState` automatically.
    pub fn step_with_sleep(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        entity_asleep: bool,
        server_paused: bool,
        out_events: &mut Vec<AnimEventKind>,
    ) {
        let _ = self.try_step_with_sleep(catalog, dt, entity_asleep, server_paused, out_events);
    }

    /// Strict sleep- and server-pause-aware variant returning [`AnimError::MissingClip`] when an
    /// awake, unpaused entity tries to advance a clip missing from `catalog`.
    pub fn try_step_with_sleep(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        entity_asleep: bool,
        server_paused: bool,
        out_events: &mut Vec<AnimEventKind>,
    ) -> Result<(), AnimError> {
        if entity_asleep || (server_paused && !self.animate_while_paused) {
            return Ok(());
        }
        if self.paused
            || self.percent_mode
            || self.current_anim_hash == 0
            || !dt.is_finite()
            || dt <= 0.0
        {
            return Ok(());
        }
        self.advance_internal(catalog, dt, "step_with_sleep", out_events)
    }

    fn record_missing_clip(
        &mut self,
        catalog: &AnimCatalog,
        anim_hash: u32,
        scenario: &'static str,
    ) -> AnimError {
        let bank_name = if !self.bank_name.is_empty() {
            Some(self.bank_name.clone())
        } else {
            catalog.bank_name(self.bank_hash).map(str::to_owned)
        };
        let anim_name = if anim_hash == self.current_anim_hash && !self.current_anim_name.is_empty()
        {
            Some(self.current_anim_name.clone())
        } else {
            catalog.anim_name(anim_hash).map(str::to_owned)
        };
        self.last_missing_clip = Some(MissingClip {
            bank_hash: self.bank_hash,
            bank_name: bank_name.clone(),
            anim_hash,
            anim_name: anim_name.clone(),
            facing: self.facing,
            scenario: scenario.to_owned(),
        });
        AnimError::MissingClip {
            bank_hash: self.bank_hash,
            bank_name,
            anim_hash,
            anim_name,
            facing: self.facing,
            scenario,
        }
    }

    fn advance_internal(
        &mut self,
        catalog: &AnimCatalog,
        dt: f32,
        scenario: &'static str,
        out_events: &mut Vec<AnimEventKind>,
    ) -> Result<(), AnimError> {
        // Softstop: a looping clip that already wrapped at least once (`anim_done == true`) or a
        // completed non-looping clip transitions immediately to a newly pushed clip on this step.
        // Never pop an unresolved queued clip without animation evidence.
        if self.anim_done && !self.queue.is_empty() {
            let next = self.queue[0];
            if catalog
                .resolve_clip(self.bank_hash, next.anim_hash, self.facing)
                .is_none()
            {
                return Err(self.record_missing_clip(catalog, next.anim_hash, scenario));
            }
            self.queue.remove(0);
            self.current_anim_hash = next.anim_hash;
            self.current_anim_name.clear();
            self.current_looping = next.looping;
            self.time_secs = 0.0;
            self.percent_mode = false;
            self.anim_done = false;
            self.last_missing_clip = None;
            return Ok(());
        }

        // Completed non-looping clip with empty queue holds its final frame indefinitely.
        if self.anim_done && !self.current_looping {
            return Ok(());
        }

        // Never fabricate AnimOver/AnimQueueOver or advance queues for missing/zero-length clips (F-017).
        let Some(clip) = catalog.resolve_clip(self.bank_hash, self.current_anim_hash, self.facing)
        else {
            return Err(self.record_missing_clip(catalog, self.current_anim_hash, scenario));
        };

        let length = clip.length_secs();
        if !length.is_finite() || length <= 0.0 {
            return Err(self.record_missing_clip(catalog, self.current_anim_hash, scenario));
        }

        let next_time = self.time_secs + dt * self.delta_time_mult;

        if next_time + COMPLETION_EPS_SECS >= length {
            if !self.queue.is_empty() {
                // Validate the next queued clip (and its duration) BEFORE popping the queue or
                // emitting AnimOver (F-017): never consume an unresolved queued clip.
                let next = self.queue[0];
                if catalog
                    .resolve_clip(self.bank_hash, next.anim_hash, self.facing)
                    .is_none()
                {
                    return Err(self.record_missing_clip(catalog, next.anim_hash, scenario));
                }
                // Switch clip BEFORE emitting AnimOver so direct listeners observe the new clip
                // at frame 0 with `AnimDone() == false` (live-verified `#17` §6.2).
                self.queue.remove(0);
                self.current_anim_hash = next.anim_hash;
                self.current_anim_name.clear();
                self.current_looping = next.looping;
                self.time_secs = 0.0;
                self.percent_mode = false;
                self.anim_done = false;
                self.last_missing_clip = None;
                out_events.push(AnimEventKind::AnimOver);
            } else if self.current_looping {
                // Wrap back to 0.0 and permanently latch `anim_done = true` (live-verified `#17`).
                self.time_secs = 0.0;
                self.anim_done = true;
                self.last_missing_clip = None;
                out_events.push(AnimEventKind::AnimOver);
            } else {
                // Non-looping single/final clip clamps at end and emits BOTH events.
                self.time_secs = length;
                self.anim_done = true;
                self.last_missing_clip = None;
                out_events.push(AnimEventKind::AnimOver);
                out_events.push(AnimEventKind::AnimQueueOver);
            }
        } else {
            self.time_secs = next_time;
            self.last_missing_clip = None;
        }
        Ok(())
    }
}
