//! Live-calibrated DST `Light` & `LightWatcher` engine (build `768999`).
//!
//! Verified to `max_err <= 7.55e-8` across all 56 live server probe points (`LIVE_DST_MEASUREMENTS.md` §5.6):
//! ```text
//! p = -falloff / ln(intensity)
//! R_calc = radius * (ln(0.01) / ln(intensity))^(1/p)
//! L_point(d) = (0.2126*r + 0.7152*g + 0.0722*b) * intensity^((d / radius)^p)   for d <= R_calc, else 0
//! ambient_luma = sqrt(ar^2 + ag^2 + ab^2),  where a_c = round(clamp(c, 0, 1) * 255) / 255
//! L_total(pos) = ambient_luma + sum_i L_point_i(d_i)
//! GetLightAngle(pos) = atan2(light.z - pos.z, light.x - pos.x).to_degrees()
//! ```

use dst_core::{Guid, Vec3};

const LIGHT_CUTOFF: f64 = 0.01;
const LUMA_R: f64 = 0.2126;
const LUMA_G: f64 = 0.7152;
const LUMA_B: f64 = 0.0722;

/// Native `Light` emitter component attached to an entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightEmitter {
    pub guid: Guid,
    pub enabled: bool,
    pub pos: Vec3,
    pub radius: f32,
    pub intensity: f32,
    pub falloff: f32,
    pub colour: [f32; 3],
    pub disable_on_scene_removal: bool,
}

impl LightEmitter {
    pub fn new(guid: Guid) -> Self {
        Self {
            guid,
            enabled: false,
            pos: Vec3::ZERO,
            radius: 1.0,
            intensity: 0.5,
            falloff: 0.5,
            colour: [1.0, 1.0, 1.0],
            disable_on_scene_removal: true,
        }
    }

    #[inline]
    fn exponent_p(&self) -> Option<f64> {
        let i = self.intensity as f64;
        let f = self.falloff as f64;
        if !i.is_finite()
            || !f.is_finite()
            || !self.radius.is_finite()
            || i <= 0.0
            || i >= 1.0
            || f <= 0.0
            || self.radius <= 0.0
        {
            return None;
        }
        let ln_i = i.ln();
        let p = -f / ln_i;
        if p.is_finite() && p > 0.0 {
            Some(p)
        } else {
            None
        }
    }

    /// Mirrors `Light:GetCalculatedRadius()` (exact live match `#17` §5.6).
    pub fn calculated_radius(&self) -> f32 {
        if !self.enabled || self.radius <= 0.0 || self.intensity <= 0.0 {
            return 0.0;
        }
        if self.intensity >= 1.0 {
            return self.radius;
        }
        let Some(p) = self.exponent_p() else {
            return 0.0;
        };
        let ln_i = (self.intensity as f64).ln();
        let ratio = LIGHT_CUTOFF.ln() / ln_i;
        if ratio <= 0.0 {
            return 0.0;
        }
        ((self.radius as f64) * ratio.powf(1.0 / p)) as f32
    }

    /// Point-light luminance contribution at distance `d` (exact live match `#17` §5.6).
    pub fn luminance_at_dist(&self, d: f32) -> f32 {
        if !self.enabled || self.radius <= 0.0 || self.intensity <= 0.0 {
            return 0.0;
        }
        let r_calc = self.calculated_radius();
        if d > r_calc {
            return 0.0;
        }
        let luma = LUMA_R * (self.colour[0] as f64)
            + LUMA_G * (self.colour[1] as f64)
            + LUMA_B * (self.colour[2] as f64);
        if luma <= 0.0 {
            return 0.0;
        }
        if d <= 0.0 {
            return luma as f32;
        }
        if self.intensity >= 1.0 {
            return luma as f32;
        }
        let Some(p) = self.exponent_p() else {
            return 0.0;
        };
        let ratio = (d as f64) / (self.radius as f64);
        let atten = (self.intensity as f64).powf(ratio.powf(p));
        (luma * atten) as f32
    }
}

/// Per-entity `LightWatcher` component tracking hysteresis and `"enterlight"`/`"enterdark"` events.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightWatcher {
    pub guid: Guid,
    pub light_thresh: f32,
    pub dark_thresh: f32,
    pub min_light_thresh: f32,
    pub in_light: bool,
    pub time_in_light: f32,
    pub time_in_dark: f32,
    pub last_light_value: f32,
    pub last_light_angle: Option<f32>,
}

impl LightWatcher {
    pub fn new(guid: Guid) -> Self {
        Self {
            guid,
            light_thresh: 0.075,
            dark_thresh: 0.05,
            min_light_thresh: 0.0,
            in_light: false,
            time_in_light: 0.0,
            time_in_dark: 0.0,
            last_light_value: 0.0,
            last_light_angle: None,
        }
    }
}

/// World-level lighting and `LightWatcher` manager.
#[derive(Clone, Debug)]
pub struct LightWorld {
    ambient_rgb: [f32; 3],
    visual_ambient_rgb: [f32; 3],
    emitters: Vec<LightEmitter>,
    watchers: Vec<LightWatcher>,
}

impl Default for LightWorld {
    fn default() -> Self {
        Self {
            ambient_rgb: [1.0, 0.902, 0.620], // default surface day ambient
            visual_ambient_rgb: [1.0, 0.902, 0.620],
            emitters: Vec::new(),
            watchers: Vec::new(),
        }
    }
}

impl LightWorld {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_dark() -> Self {
        Self {
            ambient_rgb: [0.0, 0.0, 0.0],
            visual_ambient_rgb: [0.0, 0.0, 0.0],
            emitters: Vec::new(),
            watchers: Vec::new(),
        }
    }

    /// Mirrors `TheSim:SetAmbientColour(r, g, b)` (stores exact 8-bit quantized values).
    pub fn set_ambient_colour(&mut self, r: f32, g: f32, b: f32) {
        self.ambient_rgb = [quantize_u8(r), quantize_u8(g), quantize_u8(b)];
    }

    pub fn get_ambient_colour(&self) -> [f32; 3] {
        self.ambient_rgb
    }

    /// Mirrors `TheSim:SetVisualAmbientColour(r, g, b)` (does NOT affect `get_light_at_point`).
    pub fn set_visual_ambient_colour(&mut self, r: f32, g: f32, b: f32) {
        self.visual_ambient_rgb = [quantize_u8(r), quantize_u8(g), quantize_u8(b)];
    }

    #[inline]
    pub fn ambient_luminance(&self) -> f32 {
        let r = self.ambient_rgb[0] as f64;
        let g = self.ambient_rgb[1] as f64;
        let b = self.ambient_rgb[2] as f64;
        (r * r + g * g + b * b).sqrt() as f32
    }

    // --- Emitter Registry ---

    pub fn upsert_emitter(&mut self, emitter: LightEmitter) {
        if let Some(existing) = self.emitters.iter_mut().find(|e| e.guid == emitter.guid) {
            *existing = emitter;
        } else {
            self.emitters.push(emitter);
        }
    }

    pub fn emitter(&self, guid: Guid) -> Option<&LightEmitter> {
        self.emitters.iter().find(|e| e.guid == guid)
    }

    pub fn emitter_mut(&mut self, guid: Guid) -> Option<&mut LightEmitter> {
        self.emitters.iter_mut().find(|e| e.guid == guid)
    }

    pub fn set_emitter_pos(&mut self, guid: Guid, pos: Vec3) {
        if let Some(e) = self.emitter_mut(guid) {
            e.pos = pos;
        }
    }

    pub fn remove_emitter(&mut self, guid: Guid) {
        self.emitters.retain(|e| e.guid != guid);
    }

    pub fn emitters(&self) -> &[LightEmitter] {
        &self.emitters
    }

    // --- Watcher Registry ---

    pub fn upsert_watcher(&mut self, watcher: LightWatcher) {
        if let Some(existing) = self.watchers.iter_mut().find(|w| w.guid == watcher.guid) {
            *existing = watcher;
        } else {
            self.watchers.push(watcher);
            // AddLightWatcher runs during prefab construction, before SetPosition.
            self.initialize_watcher_at(watcher.guid, Vec3::ZERO);
        }
    }

    /// Sample spawn lighting without firing an event or advancing hysteresis timers.
    /// Once a watcher has stepped, only step_watchers may change its light state.
    pub fn initialize_watcher_at(&mut self, guid: Guid, pos: Vec3) {
        let Some(i) = self.watchers.iter().position(|w| w.guid == guid) else {
            return;
        };
        if self.watchers[i].time_in_light > 0.0 || self.watchers[i].time_in_dark > 0.0 {
            return;
        }
        let value = self.get_light_at_point(pos);
        let angle = self.get_light_angle(pos);
        let watcher = &mut self.watchers[i];
        watcher.in_light = value >= watcher.light_thresh;
        watcher.last_light_value = value;
        watcher.last_light_angle = angle;
    }

    pub fn watcher(&self, guid: Guid) -> Option<&LightWatcher> {
        self.watchers.iter().find(|w| w.guid == guid)
    }

    pub fn watcher_mut(&mut self, guid: Guid) -> Option<&mut LightWatcher> {
        self.watchers.iter_mut().find(|w| w.guid == guid)
    }

    pub fn remove_watcher(&mut self, guid: Guid) {
        self.watchers.retain(|w| w.guid != guid);
    }

    /// Mirrors `TheSim:GetLightAtPoint(x, y, z)` (`#17` §5.6 exact formula).
    pub fn get_light_at_point(&self, pos: Vec3) -> f32 {
        let mut total = self.ambient_luminance() as f64;
        for e in &self.emitters {
            if !e.enabled {
                continue;
            }
            let dx = (pos.x - e.pos.x) as f64;
            let dz = (pos.z - e.pos.z) as f64;
            let d = (dx * dx + dz * dz).sqrt() as f32;
            let contrib = e.luminance_at_dist(d) as f64;
            total += contrib;
            if d == 0.0 && contrib > 0.0 {
                // Exact-center early-out observed on co-located lights at d == 0 (#17 §5.6):
                // amb_plus_d0 = ambient + 1.0, while two co-located lights at d == 0 return 1.0.
                break;
            }
        }
        total as f32
    }

    /// Mirrors `LightWatcher:GetLightAngle()` (`#17` §5.6 exact quadrant sign convention):
    /// returns angle in degrees from `pos` toward the strongest contributing point light:
    /// `atan2(light.z - pos.z, light.x - pos.x).to_degrees()`.
    /// Verified: light at `(0,0)` -> watcher at `(+2,0) => 180°`, `(-2,0) => 0°`,
    /// `(0,+2) => -90°`, `(0,-2) => +90°`.
    pub fn get_light_angle(&self, pos: Vec3) -> Option<f32> {
        let mut best_luma = 0.0f32;
        let mut best_dir: Option<(f32, f32)> = None;
        for e in &self.emitters {
            if !e.enabled {
                continue;
            }
            let dx = e.pos.x - pos.x;
            let dz = e.pos.z - pos.z;
            let d = (dx * dx + dz * dz).sqrt();
            let luma = e.luminance_at_dist(d);
            if luma > best_luma {
                best_luma = luma;
                best_dir = Some((dx, dz));
            }
        }
        best_dir.map(|(dx, dz)| dz.atan2(dx).to_degrees())
    }

    /// Advances all `LightWatcher`s by `dt`, updating hysteresis timers and emitting
    /// `(guid, entered_light: bool)` transitions (`true` = `"enterlight"`, `false` = `"enterdark"`).
    pub fn step_watchers(
        &mut self,
        dt: f32,
        positions: impl Fn(Guid) -> Option<Vec3>,
        out_events: &mut Vec<(Guid, bool)>,
    ) {
        for i in 0..self.watchers.len() {
            let guid = self.watchers[i].guid;
            let Some(pos) = positions(guid) else {
                continue;
            };
            let val = self.get_light_at_point(pos);
            let angle = self.get_light_angle(pos);
            let w = &mut self.watchers[i];
            w.last_light_value = val;
            w.last_light_angle = angle;

            if w.in_light {
                if val <= w.dark_thresh {
                    w.in_light = false;
                    w.time_in_light = 0.0;
                    w.time_in_dark = dt;
                    out_events.push((guid, false));
                } else {
                    w.time_in_light += dt;
                }
            } else if val >= w.light_thresh {
                w.in_light = true;
                w.time_in_dark = 0.0;
                w.time_in_light = dt;
                out_events.push((guid, true));
            } else {
                w.time_in_dark += dt;
            }
        }
    }
}

#[inline]
fn quantize_u8(c: f32) -> f32 {
    let q = (c.clamp(0.0, 1.0) * 255.0).round();
    (q as f64 / 255.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_lighting_has_no_synthetic_transition() {
        let guid = Guid(1);
        let mut lights = LightWorld::new_dark();
        lights.upsert_watcher(LightWatcher::new(guid));
        assert!(!lights.watcher(guid).unwrap().in_light);
        let mut events = Vec::new();
        let dt = 1.0 / 30.0;
        lights.step_watchers(dt, |_| Some(Vec3::ZERO), &mut events);
        assert!(events.is_empty());
        assert_eq!(lights.watcher(guid).unwrap().time_in_dark, dt);

        lights.set_ambient_colour(1.0, 1.0, 1.0);
        lights.upsert_watcher(LightWatcher::new(Guid(2)));
        assert!(lights.watcher(Guid(2)).unwrap().in_light);
        lights.initialize_watcher_at(guid, Vec3::ZERO);
        lights.step_watchers(dt, |_| Some(Vec3::ZERO), &mut events);
        assert_eq!(events, [(guid, true)]);

        let mut lights = LightWorld::new_dark();
        let mut light = LightEmitter::new(Guid(3));
        light.enabled = true;
        light.pos = Vec3::new(30.0, 0.0, 0.0);
        lights.upsert_emitter(light);
        lights.upsert_watcher(LightWatcher::new(guid));
        assert!(!lights.watcher(guid).unwrap().in_light);
        lights.initialize_watcher_at(guid, light.pos);
        let watcher = lights.watcher(guid).unwrap();
        assert!(watcher.in_light);
        assert_eq!(watcher.last_light_value, lights.get_light_at_point(light.pos));
        events.clear();
        lights.step_watchers(dt, |_| Some(light.pos), &mut events);
        assert!(events.is_empty());
    }
}
