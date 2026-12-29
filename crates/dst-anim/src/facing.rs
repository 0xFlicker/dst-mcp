use dst_core::Vec3;
use serde::{Deserialize, Serialize};

/// Dedicated server default `FollowCamera` heading (`scripts/cameras/followcamera.lua`).
pub const DEFAULT_CAMERA_HEADING_DEG: f32 = 45.0;

/// Dedicated server default `FollowCamera` pitch at `distance = 30`, `mindist = 15`,
/// `maxdist = 50`, `mindistpitch = 30`, `maxdistpitch = 60`:
/// `30 + 30 * (30 - 15) / (50 - 15) = 42.857143°` (live-verified on `bishop` `shot_marker`
/// to `<= 0.0003 u`).
pub const DEFAULT_CAMERA_PITCH_DEG: f32 = 30.0 + 30.0 * 15.0 / 35.0;

/// Exact art-pixel to world-unit conversion verified on headless `nullrenderer`
/// (`GetVisualBB` and `GetSymbolPosition`, build `768999`).
pub const ART_PIXELS_PER_WORLD_UNIT: f32 = 150.0;

/// DST 8-way animation facing enum matching `scripts/constants.lua` (`FACING_*`)
/// and bit positions `1 << (facing as u8)` in `anim.bin` v4 `facing_mask`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Facing {
    Right = 0,     // bit 0x01
    Up = 1,        // bit 0x02
    Left = 2,      // bit 0x04
    Down = 3,      // bit 0x08
    UpRight = 4,   // bit 0x10
    UpLeft = 5,    // bit 0x20
    DownRight = 6, // bit 0x40
    DownLeft = 7,  // bit 0x80
    #[default]
    None = 8,
}

/// Entity directional facing model (`Transform:SetNoFaced/TwoFaced/FourFaced/SixFaced/EightFaced`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FacingModel {
    #[default]
    NoFaced,
    TwoFaced,
    FourFaced,
    SixFaced,
    EightFaced,
}

impl Facing {
    /// Returns the single bit `1 << (self as u8)` for directional facings `0..8`,
    /// or `0xff` for `Facing::None`.
    #[inline]
    pub const fn bit(self) -> u8 {
        let v = self as u8;
        if v < 8 {
            1u8 << v
        } else {
            0xff
        }
    }

    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Right),
            1 => Some(Self::Up),
            2 => Some(Self::Left),
            3 => Some(Self::Down),
            4 => Some(Self::UpRight),
            5 => Some(Self::UpLeft),
            6 => Some(Self::DownRight),
            7 => Some(Self::DownLeft),
            8 => Some(Self::None),
            _ => None,
        }
    }

    /// Quantizes world rotation `yaw_deg` (DST `Transform:GetRotation()`, degrees) into a
    /// directional `Facing` relative to `camera_heading_deg` (default `45.0°` on dedicated server).
    ///
    /// Calibrated 8/8 against live build `768999` `nullrenderer` measurements on 6-faced `beefalo`
    /// (`0°->7, 45°->2, 90°->5, 135°->4, 180°->4, -90°->6`) and 4-faced `bishop` (`0°->3, 90°->1`).
    pub fn from_rotation_deg(yaw_deg: f32, camera_heading_deg: f32, model: FacingModel) -> Self {
        if matches!(model, FacingModel::NoFaced) {
            return Self::None;
        }
        // Screen-right corresponds to world yaw = 180 + camera_heading_deg (225° at heading=45°);
        // rel = 0° (screen right), 90° (screen up), 180° (screen left), 270° (screen down).
        let rel = (180.0 + camera_heading_deg - yaw_deg).rem_euclid(360.0);
        match model {
            FacingModel::NoFaced => Self::None,
            FacingModel::TwoFaced => {
                if rel <= 90.0 || rel > 270.0 {
                    Self::Right
                } else {
                    Self::Left
                }
            }
            FacingModel::FourFaced => {
                if rel < 45.0 || rel > 315.0 {
                    Self::Right
                } else if rel <= 135.0 {
                    Self::Up
                } else if rel < 225.0 {
                    Self::Left
                } else {
                    Self::Down
                }
            }
            FacingModel::SixFaced => {
                if rel < 30.0 || rel > 330.0 {
                    Self::Right
                } else if rel <= 90.0 {
                    Self::UpRight
                } else if rel <= 150.0 {
                    Self::UpLeft
                } else if rel < 210.0 {
                    Self::Left
                } else if rel < 270.0 {
                    Self::DownLeft
                } else {
                    Self::DownRight
                }
            }
            FacingModel::EightFaced => {
                if rel < 22.5 || rel >= 337.5 {
                    Self::Right
                } else if rel < 67.5 {
                    Self::UpRight
                } else if rel < 112.5 {
                    Self::Up
                } else if rel < 157.5 {
                    Self::UpLeft
                } else if rel < 202.5 {
                    Self::Left
                } else if rel < 247.5 {
                    Self::DownLeft
                } else if rel < 292.5 {
                    Self::Down
                } else {
                    Self::DownRight
                }
            }
        }
    }
}

/// Camera billboard projection basis used by `AnimState:GetSymbolPosition` on `nullrenderer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BillboardBasis {
    pub heading_deg: f32,
    pub pitch_deg: f32,
}

impl Default for BillboardBasis {
    fn default() -> Self {
        Self::default_server()
    }
}

impl BillboardBasis {
    #[inline]
    pub const fn default_server() -> Self {
        Self {
            heading_deg: DEFAULT_CAMERA_HEADING_DEG,
            pitch_deg: DEFAULT_CAMERA_PITCH_DEG,
        }
    }

    /// Projects a frame element's `(m_tx, m_ty)` art-pixel origin (plus optional local symbol
    /// offset) into world coordinates around `world_pos`.
    ///
    /// Verified against live `bishop` `atk2_pst` `shot_marker` (`rot=0°` and `rot=90°`) to
    /// `<= 0.0003 u` error (`docs/research/ANIMATION_FORMAT_AND_TIMINGS.md` §3.3).
    pub fn project_symbol_position(
        &self,
        m_tx: f32,
        m_ty: f32,
        facing: Facing,
        scale: [f32; 3],
        local_offset: Vec3,
        world_pos: Vec3,
    ) -> Vec3 {
        // Side-facing left flips the art X axis horizontally (mirrored right/left profile).
        let flip_x = if matches!(
            facing,
            Facing::Left | Facing::UpLeft | Facing::DownLeft
        ) {
            -1.0_f32
        } else {
            1.0_f32
        };

        let sx = ((m_tx + local_offset.x) / ART_PIXELS_PER_WORLD_UNIT) * scale[0] * flip_x;
        let sy = (-(m_ty + local_offset.y) / ART_PIXELS_PER_WORLD_UNIT) * scale[1];

        let h = self.heading_deg.to_radians();
        let p = self.pitch_deg.to_radians();
        let (sin_h, cos_h) = h.sin_cos();
        let (sin_p, cos_p) = p.sin_cos();

        // Screen right = (-sin(h), 0, +cos(h)), screen up = (-sin(p)*cos(h), cos(p), -sin(p)*sin(h))
        let dx = -sy * sin_p * cos_h - sx * sin_h;
        let dy = sy * cos_p;
        let dz = -sy * sin_p * sin_h + sx * cos_h + local_offset.z * scale[2];

        Vec3::new(world_pos.x + dx, world_pos.y + dy, world_pos.z + dz)
    }
}
