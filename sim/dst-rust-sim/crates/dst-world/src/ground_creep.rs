//! Native DST `GroundCreep` & `GroundCreepEntity` spider webbing layer.
//!
//! Verified on live build `768999` (`LIVE_DST_MEASUREMENTS.md` §8.2):
//! `GroundCreep:GetAsString()` encodes raw `2 * W * H` bytes (`W * H` × `u16 LE`, **no** `VRSN` header).

use dst_core::Guid;

use crate::error::WorldError;
use crate::save_codec;
use crate::world_map::WorldMap;

/// Dynamic circular creep emitter (`GroundCreepEntity` component on spider dens, spider holes, etc.).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreepCircle {
    pub guid: Guid,
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub spawner_guid: Option<Guid>,
}

/// World ground creep state (static tile creep grid + dynamic `GroundCreepEntity` circles).
#[derive(Clone, Debug, Default)]
pub struct GroundCreep {
    pub width: u32,
    pub height: u32,
    /// Raw `W * H` `u16` tile creep values (`0` = none, `> 0` = creep present).
    pub tile_creep: Vec<u16>,
    /// Dynamic circular web emitters (`GroundCreepEntity`).
    pub circles: Vec<CreepCircle>,
    pub max_radius: f32,
    pub update_interval: f32,
}

impl GroundCreep {
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width as usize) * (height as usize);
        Self {
            width,
            height,
            tile_creep: vec![0; n],
            circles: Vec::new(),
            max_radius: 10.0,
            update_interval: 1.0,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.tile_creep.resize((width as usize) * (height as usize), 0);
    }

    /// Mirrors `GroundCreep:SetFromString(data)`.
    pub fn set_from_string(&mut self, b64: &str, width: u32, height: u32) -> Result<(), WorldError> {
        let decoded = save_codec::decode_ground_creep_raw(b64, width as usize, height as usize)?;
        self.width = width;
        self.height = height;
        self.tile_creep = decoded;
        Ok(())
    }

    /// Mirrors `GroundCreep:GetAsString()`.
    pub fn get_as_string(&self) -> String {
        save_codec::encode_ground_creep_raw(&self.tile_creep)
    }

    pub fn set_max_radius(&mut self, max_radius: f32) {
        self.max_radius = max_radius.max(0.0);
    }

    pub fn set_update_interval(&mut self, interval: f32) {
        self.update_interval = interval;
    }

    /// Registers or updates a dynamic `GroundCreepEntity` circle.
    pub fn upsert_circle(&mut self, circle: CreepCircle) {
        if let Some(existing) = self.circles.iter_mut().find(|c| c.guid == circle.guid) {
            *existing = circle;
        } else {
            self.circles.push(circle);
        }
    }

    pub fn set_circle_radius(&mut self, guid: Guid, radius: f32) {
        if let Some(c) = self.circles.iter_mut().find(|c| c.guid == guid) {
            c.radius = radius.clamp(0.0, self.max_radius);
        }
    }

    pub fn set_circle_position(&mut self, guid: Guid, x: f32, z: f32) {
        if let Some(c) = self.circles.iter_mut().find(|c| c.guid == guid) {
            c.x = x;
            c.z = z;
        }
    }

    pub fn remove_circle(&mut self, guid: Guid) {
        self.circles.retain(|c| c.guid != guid);
    }

    /// Mirrors `GroundCreep:OnCreep(x, 0, z)` (`locomotor.lua:622`).
    pub fn on_creep(&self, map: &WorldMap, x: f32, z: f32) -> bool {
        // DSTCA001 can mark web cells with no associated den or circular emitter.
        if map.subtile_override.as_ref().is_some_and(|m| m.is_on_web(x, z)) {
            return true;
        }
        for c in &self.circles {
            if c.radius > 0.0 {
                let dx = x - c.x;
                let dz = z - c.z;
                if dx * dx + dz * dz <= c.radius * c.radius {
                    return true;
                }
            }
        }
        if !self.tile_creep.is_empty() && self.width == map.width && self.height == map.height {
            let (tx, ty) = map.point_to_tile_xy(x, z);
            if let Some(idx) = map.tile_index(tx, ty) {
                if self.tile_creep[idx] != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Mirrors `GroundCreep:GetTriggeredCreepSpawners(x, 0, z)` (`locomotor.lua:627`).
    pub fn get_triggered_creep_spawners(&self, x: f32, z: f32) -> Vec<Guid> {
        let mut out = Vec::new();
        for c in &self.circles {
            if c.radius > 0.0 {
                let dx = x - c.x;
                let dz = z - c.z;
                if dx * dx + dz * dz <= c.radius * c.radius {
                    out.push(c.spawner_guid.unwrap_or(c.guid));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creep_radius_respects_both_bounds() {
        let guid = Guid(3);
        let mut creep = GroundCreep::new(8, 8);
        creep.upsert_circle(CreepCircle {
            guid,
            x: 0.0,
            z: 0.0,
            radius: 2.0,
            spawner_guid: None,
        });
        creep.set_max_radius(5.0);
        for (input, expected) in [(-1.0, 0.0), (3.0, 3.0), (9.0, 5.0)] {
            creep.set_circle_radius(guid, input);
            assert_eq!(creep.circles[0].radius, expected);
        }
    }
}
