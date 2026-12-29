use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

/// Right-handed Y-up 3D vector (`+X` East, `+Y` Up, `+Z` South) matching DST world space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn length_sq(self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[inline]
    pub fn length_sq_xz(self) -> f32 {
        self.x * self.x + self.z * self.z
    }

    #[inline]
    pub fn length_xz(self) -> f32 {
        self.length_sq_xz().sqrt()
    }

    #[inline]
    pub fn dist_sq(self, other: Self) -> f32 {
        (self - other).length_sq()
    }

    #[inline]
    pub fn dist(self, other: Self) -> f32 {
        self.dist_sq(other).sqrt()
    }

    #[inline]
    pub fn dist_sq_xz(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dz = self.z - other.z;
        dx * dx + dz * dz
    }

    #[inline]
    pub fn dist_xz(self, other: Self) -> f32 {
        self.dist_sq_xz(other).sqrt()
    }

    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Converts entity-local velocity `(lx, ly, lz)` to world-space velocity given yaw `yaw_rad`
    /// (`Transform:GetRotation() * PI / 180`, live verified `#17` §5.1):
    /// `vx_w = lx*cos(theta) + lz*sin(theta)`, `vz_w = -lx*sin(theta) + lz*cos(theta)`.
    #[inline]
    pub fn local_to_world_vel(self, yaw_rad: f32) -> Self {
        let (sin_t, cos_t) = yaw_rad.sin_cos();
        Self {
            x: self.x * cos_t + self.z * sin_t,
            y: self.y,
            z: -self.x * sin_t + self.z * cos_t,
        }
    }

    /// Inverse of [`Self::local_to_world_vel`].
    #[inline]
    pub fn world_to_local_vel(self, yaw_rad: f32) -> Self {
        let (sin_t, cos_t) = yaw_rad.sin_cos();
        Self {
            x: self.x * cos_t - self.z * sin_t,
            y: self.y,
            z: self.x * sin_t + self.z * cos_t,
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}
impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}
impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Live-verified DST `anglediff(a, b)` in single-precision `f32`, returning signed `a - b`
/// wrapped into `(-180.0, 180.0]` (`LIVE_DST_MEASUREMENTS.md` §2.3).
pub fn anglediff_f32(a_deg: f32, b_deg: f32) -> f32 {
    const DEG2RAD: f32 = std::f32::consts::PI / 180.0;
    const RAD2DEG: f32 = 180.0 / std::f32::consts::PI;
    const PI: f32 = std::f32::consts::PI;
    const TWO_PI: f32 = std::f32::consts::TAU;

    if !a_deg.is_finite() || !b_deg.is_finite() {
        return 0.0;
    }
    let mut d = a_deg * DEG2RAD - b_deg * DEG2RAD;
    if d.abs() > 16.0 * TWO_PI {
        d %= TWO_PI;
    }
    while d > PI {
        d -= TWO_PI;
    }
    while d <= -PI {
        d += TWO_PI;
    }
    d * RAD2DEG
}

/// Ken Perlin 2002 Improved Noise permutation table (verified exact against live DST `perlin()`
/// to `< 1e-11` across all `#17` test vectors).
const PERLIN_PERM: [u8; 256] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69,
    142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219,
    203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230,
    220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80, 73, 209, 76,
    132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173,
    186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206,
    59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163,
    70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232,
    178, 185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162,
    241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204,
    176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141,
    128, 195, 78, 66, 215, 61, 156, 180,
];

#[inline]
fn p_lookup(idx: usize) -> usize {
    PERLIN_PERM[idx & 255] as usize
}

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(t: f64, a: f64, b: f64) -> f64 {
    a + t * (b - a)
}

#[inline]
fn grad(hash: usize, x: f64, y: f64, z: f64) -> f64 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if (h & 1) == 0 { u } else { -u }) + (if (h & 2) == 0 { v } else { -v })
}

/// Live-verified DST `_G.perlin(x, y, z)` returning improved 3D Perlin noise mapped to `[0.0, 1.0]`.
pub fn klei_perlin(x: f64, y: f64, z: f64) -> f64 {
    let fx = x.floor();
    let fy = y.floor();
    let fz = z.floor();
    let xi = (fx as i64 & 255) as usize;
    let yi = (fy as i64 & 255) as usize;
    let zi = (fz as i64 & 255) as usize;

    let rx = x - fx;
    let ry = y - fy;
    let rz = z - fz;

    let u = fade(rx);
    let v = fade(ry);
    let w = fade(rz);

    let a = p_lookup(xi) + yi;
    let aa = p_lookup(a) + zi;
    let ab = p_lookup(a + 1) + zi;
    let b = p_lookup(xi + 1) + yi;
    let ba = p_lookup(b) + zi;
    let bb = p_lookup(b + 1) + zi;

    let n = lerp(
        w,
        lerp(
            v,
            lerp(u, grad(p_lookup(aa), rx, ry, rz), grad(p_lookup(ba), rx - 1.0, ry, rz)),
            lerp(
                u,
                grad(p_lookup(ab), rx, ry - 1.0, rz),
                grad(p_lookup(bb), rx - 1.0, ry - 1.0, rz),
            ),
        ),
        lerp(
            v,
            lerp(
                u,
                grad(p_lookup(aa + 1), rx, ry, rz - 1.0),
                grad(p_lookup(ba + 1), rx - 1.0, ry, rz - 1.0),
            ),
            lerp(
                u,
                grad(p_lookup(ab + 1), rx, ry - 1.0, rz - 1.0),
                grad(p_lookup(bb + 1), rx - 1.0, ry - 1.0, rz - 1.0),
            ),
        ),
    );
    0.5 + 0.5 * n
}
