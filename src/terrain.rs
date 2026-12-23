//! Procedural planet terrain: one function from a direction on the sphere to a height in meters.
//!
//! 3D gradient noise (Perlin's improved noise) stacked into fractal layers, sampled straight on
//! the unit-sphere point, so there are no seams or pinched poles. Sea level is 0 m, the deepest
//! trench is about -11 km, the highest peaks about 8.8 km, at Earth's real scale (6,371 km radius).
//!
//! The height only knows how much detail to add through `max_freq`: octaves finer than what the
//! screen can show are left out (and fade in smoothly while zooming), so the same function works
//! from orbit down to centimeters.

use crate::camera::Camera;
use crate::planet::{self, BiomeMode, PlanetSettings, BIOME_COUNT, DEFAULT_COVER};
use glam::DVec3;

pub const EARTH_RADIUS_M: f64 = 6_371_000.0;
/// Finest noise frequency ever used (feature size about 0.4 m).
pub const MAX_FREQ_CAP: f64 = 16_777_216.0;
/// The finest terrain feature drawn is about this many screen pixels wide.
pub const WAVE_PX: f64 = 40.0;
/// Absolute limit on the surface height, meters: the bounding sphere of ray tests and a test limit. The ceiling the world
/// terrain actually bends over at is set by `ceil_start()` / `ceil_peak()` (env CEIL_START / PEAK_M), always below this.
pub const MAX_PEAK_M: f64 = 100_000.0;
/// The highest the legacy (non-world) terrain bends toward, meters.
const LEGACY_PEAK_M: f64 = 8_848.0;
/// Measured standard deviation of the raw ridged noise (see `rel` in `height_world`): amplitudes below are in meters of
/// standard deviation, so the noise is divided by this to make a "1300" really mean about 1300 m.
const RAW_STD: f64 = 0.13;
/// Deepest the sea goes, meters.
pub const MAX_DEPTH_M: f64 = 10_994.0;

/// Ridge octaves that make up the mountain belts (frequencies 7, 14, 28, 56); finer ones are detail.
const MACRO_RIDGE_OCTAVES: u32 = 4;
/// Average of one ridged noise octave, `(1 - |n|)^2` with improved Perlin noise.
const RIDGE_MEAN: f64 = 0.64;
/// Height of the mountain belts themselves (the broad shape), before the crags are added on top.
const MACRO_PEAK_M: f64 = 4_800.0;
/// Ridged fractal on top of rugged ground: it makes the ridges and valleys (5-60 km scale and finer).
/// The signal (measured from its average) spreads about 0.12, so CRAG_AMP is roughly meters per 0.12.
const CRAG_AMP: f64 = 9_000.0;
const CRAG_PERSISTENCE: f64 = 0.64;
/// Crag octaves from this one on (about 5 km features and finer) fade faster, so the fine grain stays calm.
const CRAG_KNEE: u32 = 4;
const CRAG_FINE_PERSISTENCE: f64 = 0.36;
/// Rounding of the ridge creases in the fine crag octaves (noise units).
const FINE_CREASE: f64 = 0.05;
const HILLS_M: f64 = 600.0;
/// Rolling relief of the plains (meters) and how fast it fades toward fine detail: smooth, soft ground.
const PLAIN_HILLS_M: f64 = 45.0;
const HILLS_PERSISTENCE: f64 = 0.5;
/// Hills and rolling ground: from these octaves on (about 3 km features and finer) the strength falls this fast per
/// octave, so below that scale the ground is smooth with only a faint grain.
const HILLS_KNEE: u32 = 6;
const ROLL_KNEE: u32 = 3;
const FINE_GRAIN_PERSISTENCE: f64 = 0.33;
/// Soft rolling hills on the plains: amplitude in meters (a few km wide, fading to nothing at fine scales).
const PLAIN_ROLL_M: f64 = 450.0;
/// Mesa terraces: height of one step (m).
const MESA_STEP: f64 = 75.0;
/// Dune fields: ridged noise (about +-0.12) times this is a few tens of meters of dune.
const DUNE_AMP: f64 = 450.0;
/// Height of the rock domes on the plains (m).
const DOME_M: f64 = 140.0;
/// Ridge noise below this is plain, above it (over the span) it rises to peaks.
const RIDGE_LOW: f64 = 0.30;
const RIDGE_SPAN: f64 = 0.45;

/// Continent noise value above which there is land (tuned for about 45 % land: a fantasy world, a bit more land than Earth).
const SEA: f64 = 0.05;
/// How far below SEA the continent noise has to go to reach the abyssal plain.
const DEPTH_SPAN: f64 = 0.20;

/// Heights above 6 km bend over smoothly toward the highest peak, instead of being cut flat at it.
fn soft_peak(h: f64) -> f64 {
    const KNEE: f64 = 6_000.0;
    if h <= KNEE {
        return h;
    }
    let span = LEGACY_PEAK_M - KNEE;
    KNEE + span * ((h - KNEE) / span).tanh()
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct Terrain {
    perm: [u8; 512],
    settings: PlanetSettings,
    /// The generated world (plates, uplift and water: see worldgen.rs). When there is one, the ground is that grid plus
    /// a fine layer of detail; without one the older noise function below is used (tests and comparisons).
    world: Option<std::sync::Arc<crate::worldgen::WorldGrid>>,
}

/// Anything that can say how high the ground is in a direction: the terrain function itself or the
/// tile layers built from it.
pub trait HeightSource: Sync {
    /// Height above (positive) or below (negative) sea level in meters, with detail up to `max_freq`.
    fn height_m(&self, d: DVec3, max_freq: f64) -> f64;

    /// Changes whenever the ground is edited by hand (0 for a source that cannot be). A mesh made while it changes is
    /// not a snapshot of any one state.
    fn edit_version(&self) -> u64 {
        0
    }

    /// Like `height_m`, but a source that makes its data lazily must not make any here: it answers from
    /// what exists (coarser data stands in). For quick tests that only need roughly the right height.
    fn height_m_peek(&self, d: DVec3, max_freq: f64) -> f64 {
        self.height_m(d, max_freq)
    }

    /// Ground cover colour (biome) at a direction and height; the plain forest green when the source has none.
    fn cover(&self, _d: DVec3, _h: f64) -> [f32; 3] {
        DEFAULT_COVER
    }

    /// How much the beach is sand rather than stone varies along a coast: a smooth -0.6..0.6 wobble with blobs about
    /// 1.5 km across, from the direction alone (so it holds still however the view changes). 0 without biomes.
    fn beach_noise(&self, _d: DVec3) -> f32 {
        0.0
    }

    /// Meters added to heights when choosing colours (the planet's sea level; 0 when the source has none).
    fn alt_shift(&self) -> f64 {
        0.0
    }

    /// How sandy the beaches are here (0..1); all sand when the source has no biomes.
    fn sandy(&self, _d: DVec3, _h: f64) -> f32 {
        1.0
    }

    /// Radius of the visible surface in the direction `d` (a unit vector). The sea is a flat sphere.
    fn ground_radius(&self, d: DVec3, max_freq: f64) -> f64 {
        1.0 + self.height_m(d, max_freq).max(0.0) / EARTH_RADIUS_M
    }

    /// Get ready for lookups at these (direction, detail limit) points: sources that make their data
    /// lazily can build everything missing at once, in parallel. Does nothing by default.
    fn prefetch(&self, _points: &[(DVec3, f64)]) {}

    /// `ground_radius` that never makes data (see `height_m_peek`): for things that run on the main thread every frame.
    fn ground_radius_peek(&self, d: DVec3, max_freq: f64) -> f64 {
        1.0 + self.height_m_peek(d, max_freq).max(0.0) / EARTH_RADIUS_M
    }

    /// First point where a ray from `origin` along `dir` meets the surface (one detail limit everywhere).
    fn pick_ray(&self, origin: DVec3, dir: DVec3, max_freq: f64) -> Option<DVec3> {
        march(origin, dir, &|u| self.ground_radius(u, max_freq))
    }
}

/// Ray vs surface: first point where a ray from `origin` along `dir` goes below the ground.
/// `radius` gives the ground radius in a (unit) direction.
pub fn march(origin: DVec3, dir: DVec3, radius: &dyn Fn(DVec3) -> f64) -> Option<DVec3> {
    let rb = 1.0 + (MAX_PEAK_M + 50.0) / EARTH_RADIUS_M;
    let b = origin.dot(dir);
    let disc = b * b - (origin.dot(origin) - rb * rb);
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let (mut t, t_end) = ((-b - sq).max(0.0), -b + sq);
    let gap_at = |t: f64| {
        let p = origin + dir * t;
        let r = p.length();
        r - radius(p / r)
    };
    let mut prev = t;
    for _ in 0..600 {
        let gap = gap_at(t);
        if gap <= 1e-9 * t.max(1e-3) {
            // Hit (or overshot): bisect between the last point above ground and this one.
            let (mut lo, mut hi) = (prev, t);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if gap_at(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return Some(origin + dir * hi);
        }
        prev = t;
        t += (gap * 0.6).max(1e-9 + t * 1e-6);
        if t > t_end {
            return None;
        }
    }
    None
}

/// A height source plus how much detail to ask for. Detail follows distance from the camera:
/// near ground gets the finest octaves the screen can show, far ground coarser ones (so far away
/// only a few cheap, coarse tiles are needed).
#[derive(Clone, Copy)]
pub struct TerrainRef<'a> {
    pub terrain: &'a dyn HeightSource,
    /// The finest detail limit (what the ground right under the camera gets).
    pub max_freq: f64,
    lod: Option<(DVec3, f64, f64)>, // eye, lens focal_px, radius of the ground under the camera
    /// Set by `capped`: the finest detail the scene allows (ground meshes never use finer height tiles).
    pub detail_cap: Option<f64>,
}

impl<'a> TerrainRef<'a> {
    /// Detail follows distance from this camera; `height_px` is the window height.
    pub fn new(terrain: &'a dyn HeightSource, camera: &Camera, height_px: f64) -> TerrainRef<'a> {
        let focal = Camera::focal_px(height_px);
        TerrainRef { terrain, max_freq: max_freq(camera.height(), focal), lod: Some((camera.eye64(), focal, camera.floor)), detail_cap: None }
    }

    /// The same, but never finer than `cap` (the outside map view stays soft however close you get).
    pub fn capped(mut self, cap: f64) -> TerrainRef<'a> {
        self.max_freq = self.max_freq.min(cap).max(1.0);
        self.detail_cap = Some(cap);
        self
    }

    /// One detail limit everywhere.
    pub fn fixed(terrain: &'a dyn HeightSource, max_freq: f64) -> TerrainRef<'a> {
        TerrainRef { terrain, max_freq, lod: None, detail_cap: None }
    }

    /// Detail limit for the ground in direction `d`.
    pub fn freq_at(&self, d: DVec3) -> f64 {
        match self.lod {
            None => self.max_freq,
            Some((eye, focal, r)) => {
                let dist = (d * r - eye).length().max(1e-12);
                (focal / (WAVE_PX * dist)).clamp(1.0, self.max_freq.max(1.0))
            }
        }
    }

    pub fn height_m(&self, d: DVec3) -> f64 {
        self.terrain.height_m(d, self.freq_at(d))
    }

    /// Build ahead whatever lookups at these directions will need (see `HeightSource::prefetch`).
    pub fn prefetch(&self, dirs: &[DVec3]) {
        let pts: Vec<(DVec3, f64)> = dirs.iter().map(|d| (*d, self.freq_at(*d))).collect();
        self.terrain.prefetch(&pts);
    }

    /// Surface radius without making any tile (see `HeightSource::height_m_peek`): for culling tests.
    pub fn radius_peek(&self, d: DVec3) -> f64 {
        1.0 + self.terrain.height_m_peek(d, self.freq_at(d)).max(0.0) / EARTH_RADIUS_M
    }

    /// Distance from the globe's center to the visible surface (water is a flat sphere at sea level).
    pub fn radius(&self, d: DVec3) -> f64 {
        1.0 + self.height_m(d).max(0.0) / EARTH_RADIUS_M
    }

    /// First point where a ray meets the surface.
    pub fn pick(&self, origin: DVec3, dir: DVec3) -> Option<DVec3> {
        march(origin, dir, &|u| self.radius(u))
    }

    /// The same without making any tile (coarser data stands in where finer is not there yet): for the cursor.
    pub fn pick_peek(&self, origin: DVec3, dir: DVec3) -> Option<DVec3> {
        march(origin, dir, &|u| self.radius_peek(u))
    }
}

impl HeightSource for Terrain {
    fn height_m(&self, d: DVec3, max_freq: f64) -> f64 {
        self.height_fn(d, max_freq)
    }

    fn cover(&self, d: DVec3, h: f64) -> [f32; 3] {
        self.cover_at(d, h)
    }

    fn sandy(&self, d: DVec3, h: f64) -> f32 {
        planet::blend_sandy(&self.biome_weights(d, h))
    }

    fn alt_shift(&self) -> f64 {
        self.settings.sea_level_m
    }

    fn beach_noise(&self, d: DVec3) -> f32 {
        const F: f64 = 4000.0; // unit sphere -> ~1.6 km blobs
        (self.noise(d.x * F + 101.0, d.y * F - 37.0, d.z * F + 11.0) * 0.6).clamp(-0.6, 0.6) as f32
    }
}

impl Terrain {
    /// The default planet with this seed.
    pub fn new(seed: u64) -> Terrain {
        Terrain::with_settings(&PlanetSettings { seed, ..PlanetSettings::default() })
    }

    pub fn with_settings(settings: &PlanetSettings) -> Terrain {
        let seed = settings.seed;
        let mut p: Vec<u8> = (0..=255).collect();
        let mut s = seed;
        for i in (1..256).rev() {
            let j = (splitmix(&mut s) % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Terrain { perm, settings: settings.clone(), world: None }
    }

    /// The same planet, with its ground taken from a generated world.
    pub fn with_world(mut self, grid: std::sync::Arc<crate::worldgen::WorldGrid>) -> Terrain {
        self.world = Some(grid);
        self
    }

    pub fn has_world(&self) -> bool {
        self.world.is_some()
    }


    /// The same noise, for other generators (worldgen.rs).
    pub fn noise3(&self, x: f64, y: f64, z: f64) -> f64 {
        self.noise(x, y, z)
    }

    /// Perlin's improved gradient noise, roughly -1..1.
    fn noise(&self, x: f64, y: f64, z: f64) -> f64 {
        if self.world.is_some() {
            return self.noise_aperiodic(x, y, z);
        }
        let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
        let xi = (fx as i64).rem_euclid(256) as usize;
        let yi = (fy as i64).rem_euclid(256) as usize;
        let zi = (fz as i64).rem_euclid(256) as usize;
        let (x, y, z) = (x - fx, y - fy, z - fz);
        let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let (u, v, w) = (fade(x), fade(y), fade(z));
        let p = &self.perm;
        let a = p[xi] as usize + yi;
        let aa = p[a] as usize + zi;
        let ab = p[a + 1] as usize + zi;
        let b = p[xi + 1] as usize + yi;
        let ba = p[b] as usize + zi;
        let bb = p[b + 1] as usize + zi;
        let grad = |h: u8, x: f64, y: f64, z: f64| {
            let h = h & 15;
            let u = if h < 8 { x } else { y };
            let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { z };
            (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
        };
        let lerp = |t: f64, a: f64, b: f64| a + t * (b - a);
        lerp(
            w,
            lerp(
                v,
                lerp(u, grad(p[aa], x, y, z), grad(p[ba], x - 1.0, y, z)),
                lerp(u, grad(p[ab], x, y - 1.0, z), grad(p[bb], x - 1.0, y - 1.0, z)),
            ),
            lerp(
                v,
                lerp(u, grad(p[aa + 1], x, y, z - 1.0), grad(p[ba + 1], x - 1.0, y, z - 1.0)),
                lerp(u, grad(p[ab + 1], x, y - 1.0, z - 1.0), grad(p[bb + 1], x - 1.0, y - 1.0, z - 1.0)),
            ),
        )
    }

    /// The same gradient noise, but the lattice corners get their gradients from a hash of their position instead of a
    /// 256-entry table: the table repeats every 256 cells, which tiles any fine octave over the globe like wallpaper.
    fn noise_aperiodic(&self, x: f64, y: f64, z: f64) -> f64 {
        let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
        let (xi, yi, zi) = (fx as i64, fy as i64, fz as i64);
        let (x, y, z) = (x - fx, y - fy, z - fz);
        let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let (u, v, w) = (fade(x), fade(y), fade(z));
        let seed = self.settings.seed;
        let corner = |dx: i64, dy: i64, dz: i64| -> u8 {
            let mut s = seed
                ^ ((xi + dx) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ ((yi + dy) as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ ((zi + dz) as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
            (splitmix(&mut s) >> 59) as u8 & 15
        };
        let grad = |h: u8, x: f64, y: f64, z: f64| {
            let u = if h < 8 { x } else { y };
            let v = if h < 4 { y } else if h == 12 || h == 14 { x } else { z };
            (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
        };
        let lerp = |t: f64, a: f64, b: f64| a + t * (b - a);
        lerp(
            w,
            lerp(
                v,
                lerp(u, grad(corner(0, 0, 0), x, y, z), grad(corner(1, 0, 0), x - 1.0, y, z)),
                lerp(u, grad(corner(0, 1, 0), x, y - 1.0, z), grad(corner(1, 1, 0), x - 1.0, y - 1.0, z)),
            ),
            lerp(
                v,
                lerp(u, grad(corner(0, 0, 1), x, y, z - 1.0), grad(corner(1, 0, 1), x - 1.0, y, z - 1.0)),
                lerp(u, grad(corner(0, 1, 1), x, y - 1.0, z - 1.0), grad(corner(1, 1, 1), x - 1.0, y - 1.0, z - 1.0)),
            ),
        )
    }

    /// Octave weight: 1 well below the detail limit, fading to 0 at it.
    fn octave_weight(freq: f64, max_freq: f64) -> f64 {
        (max_freq / freq).log2().clamp(0.0, 1.0)
    }

    /// In world mode every octave looks at the lattice from its own angle: gradient noise lines up with its lattice axes,
    /// and with all octaves on the same lattice the grain adds up into long straight streaks. Turning each octave by a
    /// different rotation spreads that out in every direction. (The legacy terrain keeps its lattice as it was.)
    fn octave_point(&self, o: u32, x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        if self.world.is_none() {
            return (x, y, z);
        }
        static TABLE: std::sync::OnceLock<Vec<[f64; 9]>> = std::sync::OnceLock::new();
        let t = TABLE.get_or_init(|| {
            (0..40)
                .map(|i| {
                    let i = i as f64;
                    let a = [ (i * 1.7 + 1.0).sin(), (i * 2.3).cos(), (i * 0.9 + 2.0).sin() + 0.3 ];
                    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                    let (ux, uy, uz) = (a[0] / l, a[1] / l, a[2] / l);
                    let ang = 0.9 + i * 1.3;
                    let (c, s) = (ang.cos(), ang.sin());
                    let k = 1.0 - c;
                    // Rodrigues' rotation about (ux, uy, uz).
                    [
                        c + ux * ux * k, ux * uy * k - uz * s, ux * uz * k + uy * s,
                        uy * ux * k + uz * s, c + uy * uy * k, uy * uz * k - ux * s,
                        uz * ux * k - uy * s, uz * uy * k + ux * s, c + uz * uz * k,
                    ]
                })
                .collect()
        });
        let m = &t[(o as usize).min(39)];
        (m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z)
    }

    /// "Eroded" fractal noise: every octave is damped by how steep the ground already is (the sum of the slopes of the
    /// octaves below it), so slopes keep growing finer ridges and gullies while the flat bits (valley floors, plateaus)
    /// stay smooth. That is what water does to a landscape, and it works at any scale and any place without a grid.
    fn eroded_fbm(&self, d: DVec3, f0: f64, octaves: u32, max_freq: f64, damping: f64) -> f64 {
        let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, f0);
        let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
        for o in 0..octaves {
            let w = Self::octave_weight(f, max_freq);
            if w <= 0.0 {
                break;
            }
            let off = 17.3 * o as f64;
            let (px, py, pz) = self.octave_point(o, d.x * f + off, d.y * f - off, d.z * f + 0.5 * off);
            let n = self.noise(px, py, pz);
            const E: f64 = 0.02;
            // Slope of this octave in noise units, scaled so that it is relative to the octave's own strength.
            let dx = (self.noise(px + E, py, pz) - n) / E;
            let dy = (self.noise(px, py + E, pz) - n) / E;
            let dz = (self.noise(px, py, pz + E) - n) / E;
            gx += dx * amp;
            gy += dy * amp;
            gz += dz * amp;
            let damp = 1.0 / (1.0 + damping * (gx * gx + gy * gy + gz * gz));
            sum += n * amp * damp * w;
            norm += amp;
            amp *= 0.5;
            f *= 2.0;
        }
        sum / norm.max(1e-9)
    }

    /// Fractal noise: each octave doubles the frequency and scales the strength by `persistence`.
    fn fbm(&self, d: DVec3, f0: f64, persistence: f64, octaves: u32, max_freq: f64, ridged: bool) -> f64 {
        self.fbm_ex(d, f0, persistence, octaves, max_freq, ridged, u32::MAX, persistence)
    }

    /// Like `fbm`, but from octave `knee` on the strength falls by `fine_persistence` per octave instead:
    /// keeps the big shapes as they are and calms the fine grain (and, for ridged noise, rounds the ridge creases).
    fn fbm_ex(&self, d: DVec3, f0: f64, persistence: f64, octaves: u32, max_freq: f64, ridged: bool, knee: u32, fine_persistence: f64) -> f64 {
        let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, f0);
        for o in 0..octaves {
            norm += amp;
            let w = Self::octave_weight(f, max_freq);
            if w > 0.0 {
                // Each octave gets its own offset so the lattices don't line up.
                let off = 17.3 * o as f64;
                let (px, py, pz) = self.octave_point(o, d.x * f + off, d.y * f - off, d.z * f + 0.5 * off);
                let n = self.noise(px, py, pz);
                // Ridged octaves are measured from their average, so leaving octaves out (low detail) leaves the average
                // behind instead of a big hole: zooming out must not sink the mountains.
                let v = if ridged {
                    // Fine octaves get a rounded crease (|n| smoothed near 0): sharp peaks stay, needle noise goes.
                    let a = if o >= knee { (n * n + FINE_CREASE * FINE_CREASE).sqrt() - FINE_CREASE } else { n.abs() };
                    (1.0 - a).powi(2) - RIDGE_MEAN
                } else {
                    n
                };
                sum += v * amp * w;
            }
            amp *= if o + 1 >= knee { fine_persistence } else { persistence };
            f *= 2.0;
        }
        sum / norm
    }

    pub fn settings(&self) -> &PlanetSettings {
        &self.settings
    }

    /// Continent noise value above which there is land: the "land amount" setting moves it.
    fn sea(&self) -> f64 {
        SEA + (0.5 - self.settings.land) * 0.3
    }

    /// Temperature and moisture (both 0..1) at sea level for a direction: cold toward the poles, wet near the
    /// equator and in the 60 degree belts, dry in the 30 degree belts and inland. The climate does not change
    /// with zoom (no detail limit), and does not depend on the ground height (mountains cool it later, in `cover`).
    pub fn climate(&self, d: DVec3) -> (f64, f64) {
        const NO_LIMIT: f64 = 1e12;
        let s = &self.settings;
        let rot = DVec3::new(d.y, d.z, d.x);
        let (mut t, mut m) = match s.biomes {
            BiomeMode::Patchwork => (0.5 + 2.2 * self.fbm(d, 4.0, 0.5, 3, NO_LIMIT, false), 0.5 + 2.2 * self.fbm(rot, 3.0, 0.5, 3, NO_LIMIT, false)),
            _ => {
                let lat = d.z.clamp(-1.0, 1.0).asin();
                let inland = match self.world.as_ref() {
                    Some(w) => smooth(0.0, 900.0, w.height_smooth(d)),
                    None => smooth(0.05, 0.35, self.fbm(d, 1.4, 0.5, 4, NO_LIMIT, false) - self.sea()),
                };
                (
                    lat.cos().powf(1.3) + 0.6 * self.fbm(d, 2.3, 0.5, 3, NO_LIMIT, false),
                    0.55 + 0.20 * (6.0 * lat).cos() + 0.8 * self.fbm(rot, 2.0, 0.5, 3, NO_LIMIT, false) - 0.15 * inland,
                )
            }
        };
        t += (s.climate - 0.5) * 0.7;
        m += (s.wetness - 0.5) * 0.7;
        (t.clamp(0.0, 1.0), m.clamp(0.0, 1.0))
    }

    /// Biome memberships at a direction and ground height (m): higher is colder.
    pub fn biome_weights(&self, d: DVec3, h: f64) -> [f64; BIOME_COUNT] {
        if let BiomeMode::Single(b) = self.settings.biomes {
            let mut w = [0.0; BIOME_COUNT];
            w[b.index()] = 1.0;
            return w;
        }
        let (t, m) = self.climate(d);
        planet::weights((t - 0.00013 * h.max(0.0)).clamp(0.0, 1.0), m)
    }

    /// Ground cover colour here (see `planet::Biome::cover`).
    pub fn cover_at(&self, d: DVec3, h: f64) -> [f32; 3] {
        planet::blend_cover(&self.biome_weights(d, h))
    }

    /// The terrain function itself: height in meters above the sea surface, with detail up to `max_freq`.
    pub fn height_fn(&self, d: DVec3, max_freq: f64) -> f64 {
        match self.world.as_ref() {
            Some(w) => self.height_world(w, d, max_freq) - self.settings.sea_level_m,
            None => self.height_raw(d, max_freq) - self.settings.sea_level_m,
        }
    }

    /// The ground of a generated world: the smooth grid height, a wandering fractal coast, and fine relief below the
    /// grid that is rough on steep ground and calm in the big valleys.
    fn height_world(&self, w: &crate::worldgen::WorldGrid, d: DVec3, max_freq: f64) -> f64 {
        // The finest thing the grid can say is about two of its cells wide; the noise starts there.
        let cell = std::f64::consts::FRAC_PI_2 / w.n as f64;
        let f0 = 0.5 / cell;
        // The grid has 20 km cells, and its contours show it: diagonal coasts come out as even scallops, straight edges run
        // along the cell lines. Looking the grid up through a warp breaks all of that up.
        // Each scale fades out when the mesh is too coarse to show it (same rule as the octaves), so it cannot alias into jitter.
        let gw = |k: f64, f: f64, a: f64| self.noise(d.x * f + k, d.y * f - k, d.z * f + 0.5 * k) * a * Self::octave_weight(f, max_freq);
        // Four scales (about 100 km, 33 km, 10 km and 3 km wavelength) so a coast has bays inside bays, not one smooth S.
        // The two finest warps (about 10 km and 3 km) moved the shoreline sideways by whole kilometres on flat coasts, whatever the
        // slope, and read as a squiggly, serrated coast. They are turned down (WARP2 / WARP3 multiply them; 1 = the old strength).
        let wk = warp_k(); let comp = |o: f64| gw(5.0 + o, 60.0, 0.0034) + gw(105.0 + o, 190.0, 0.0017 * wk[0]) + gw(205.0 + o, 640.0, 0.0004 * wk[1]) + gw(305.0 + o, 2100.0, 0.00008 * wk[2]);
        let dg = (d + DVec3::new(comp(0.0), comp(14.0), comp(36.0))).normalize();
        let base = w.height_smooth(dg);
        // The grid is a lattice of 20 km cells and the sea-level contour of its interpolation scallops at the lattice pitch
        // (even teeth along diagonal coasts, lobes along straight ones). Averaging the height over a disc about one cell wide
        // removes that pitch exactly, and leaves the coast where it was (the mean of a sloping field is the field).
        let base = if base.abs() < 260.0 && coast_blur_km() > 0.0 {
            let eps = coast_blur_km() * 1000.0 / EARTH_RADIUS_M;
            let a = if d.x.abs() < 0.8 { DVec3::X } else { DVec3::Y };
            let u1 = d.cross(a).normalize();
            let u2 = d.cross(u1);
            let mut s = base;
            for k in 0..8 {
                let ang = std::f64::consts::TAU * (k as f64 + 0.5) / 8.0;
                s += w.height_smooth((dg + (u1 * ang.cos() + u2 * ang.sin()) * eps).normalize());
            }
            let avg = s / 9.0;
            let m = 1.0 - smooth(160.0, 260.0, base.abs());
            base + (avg - base) * m
        } else {
            base
        };
        // The grid's very highest cells are table tops (the solver piles uplift there): ease them down so relief can ride on
        // top of them instead of being cut off by the ceiling.
        // Broad high belts: stretch what the grid says above `stretch_start()` so whole ranges stand taller, not just their crests.
        let base = if base > stretch_start() { stretch_start() + (base - stretch_start()) * stretch_k() } else { base };
let (es, ew) = (ease_start(), ease_span());
        let base = if base > es { es + ew * ((base - es) / ew).tanh() } else { base };
        // Near the coast the grid is nearly flat, so a little fractal noise decides where exactly the water ends:
        // bays, spits and islets at every scale instead of a smooth blob.
        let near_coast = 1.0 - smooth(60.0, 160.0, base.abs());
        // Some coasts are ragged and some are smooth: the strength follows slow noise, and the noise dies off a little faster
        // toward the fine scales, so the shoreline is not the same squiggle everywhere.
        let ragged = 0.3 + 1.0 * smooth(-0.35, 0.35, self.fbm(d, 5.0, 0.5, 3, max_freq, false));
        // Persistence 0.34 (was 0.42): on a nearly flat shore the fine octaves move the waterline by whole kilometres, so
        // they are calmed to stop the squiggle; the big bays keep their size.
        let b = if near_coast > 0.0 {
            // On a nearly flat shore a few metres of noise move the waterline by kilometres, so the noise is limited to what
            // moves the line sideways by at most `coast_lat_m()` (slope x distance): steep coasts keep all of it, flat plains
            // get a calm, natural shoreline instead of a squiggle.
            let eps = 3000.0 / EARTH_RADIUS_M;
            let t1 = if d.x.abs() < 0.8 { DVec3::X } else { DVec3::Y };
            let t1 = d.cross(t1).normalize();
            let t2 = d.cross(t1);
            let gx = w.height_smooth((dg + t1 * eps).normalize()) - w.height_smooth((dg - t1 * eps).normalize());
            let gy = w.height_smooth((dg + t2 * eps).normalize()) - w.height_smooth((dg - t2 * eps).normalize());
            let slope = (gx * gx + gy * gy).sqrt() / 6000.0;
            let amp = (70.0 * ragged * near_coast).min(slope * coast_lat_m());
            base + self.fbm(d, 3.0 * f0, 0.34, 14, max_freq, false) * amp
        } else {
            base
        };
        let land = smooth(15.0, 300.0, b);
        if v2_on() {
            return self.height_v2(w, d, dg, b, land, max_freq);
        }
        // The relief the grid cannot show: ridges and gullies starting at about 300 km, strongest where the ground is
        // high and steep, calm in the big river valleys.
        // Warp where the ridges are looked up with a slow noise field, so they bend instead of running straight.
        let warp = |k: f64| self.noise(d.x * 9.0 + k, d.y * 9.0 - k, d.z * 9.0 + 0.5 * k) * 0.012;
        let dw = (d + DVec3::new(warp(31.0), warp(57.0), warp(83.0))).normalize();
        // The valley mask comes from a 20 km grid: look it up through a second, finer warp so its cell edges do not show.
        let warp2 = |k: f64| self.noise(d.x * 70.0 + k, d.y * 70.0 - k, d.z * 70.0 + 0.5 * k) * 0.0035;
        // Built on the same warped lookup as the base height, so rivers sit where the grid put them.
        let dv = (dg + DVec3::new(warp2(11.0), warp2(23.0), warp2(47.0))).normalize();
        let rough = (120.0 + 0.6 * b.max(0.0)).min(2200.0) * (1.0 - 0.75 * w.valley_at(dv));
        let e = self.eroded_fbm(dw, f0 / 8.0, 26, max_freq, 0.8);
        // Break the symmetry of the old noise: peaks a bit sharper than the dips (hills stand out, valleys are shallower).
        let e = if e > 0.0 { e * e_up() } else { e * e_down() } * e_k();
        // Slow "character" field (regions about 700 km wide): some places are rough and tall, some calm. It scales both the
        // old noise and the mountain relief, so the terrain is not equally busy everywhere.
        let chr = 0.6 + 0.9 * smooth(-0.35, 0.35, self.fbm(d, 7.0, 0.5, 3, max_freq, false));
        let n = self.fbm(d, f0, 0.5, 22, max_freq, false);
        let vv = w.valley_at(dv);
        // High ground is where the grid says least about the relief (a summit is flat at 20 km), so the fine noise carries
        // it: stronger with height, plus sharp ridged crags on the real mountains.
        let mountain_t = smooth(900.0, 3200.0, b);
        let crag = if mountain_t > 0.0 {
            // Big ridges and valleys a few tens of km apart give the mountains their height; the finer crags on top give the
            // rock its texture and are kept lower so the whole thing is not wrinkled noise.
            let big = self.fbm_ex(dw, big_f(), 0.5, 6, max_freq, true, u32::MAX, 0.5) * (big_amp() / RAW_STD);
            let crags = self.fbm_ex(dw, crag_f(), 0.64, 20, max_freq, true, 3, 0.30) * (crag_amp() / RAW_STD);
            // Up and down are scaled apart: peaks get the up gain, and the dips get a small NEGATIVE gain, so a dip turns into
            // a low bump. The terrain never digs below the grid height, and the zero crossings become sharp valley creases.
            let rel = big + crags;
            // The gain slides smoothly from the down gain to the up gain as the noise climbs from 0 to `ramp()` meters, so there
            // is no kink where the noise crosses zero (a kink there turns the relief into mesas with cliff walls).
            let rel = rel * (mtn_down() + (mtn_up() - mtn_down()) * smooth(0.0, gain_ramp(), rel));
            // Soft limits so a crest or a valley never goes off the scale (a clamp would leave flat tables): crests bend over
            // toward `cap_up()` meters above the grid, valleys toward `cap_dn()` below it.
            let rel = if rel > 0.0 { cap_up() * (rel / cap_up()).tanh() } else { -cap_dn() * (-rel / cap_dn()).tanh() };
            let rel = rel * chr * mountain_t * land * (1.0 - 0.5 * vv);
            // Valleys can only cut a fraction of the way down from the ground they sit on: tall belts get deep valleys between
            // their crests (so the tops are ridges, not flat table tops), foothills only shallow ones, and nothing digs below sea.
            let lim = dip_frac() * b.max(1.0);
            if rel < 0.0 { -lim * (-rel / lim).tanh() } else { rel }
        } else {
            0.0
        };
        // Gullies that follow the slope of the grid (steeper ground gets more), on top of a calmer version of the noise.
        let gully = if land > 0.0 { self.gullies(w, dg, max_freq) * gully_k() * land * (1.0 - 0.75 * vv) } else { 0.0 };
        // Big valleys sit a little below their sides, so the rivers have a floor to run on.
        let incise = 45.0 * vv * smooth(120.0, 400.0, b);
        let h = b + e * 5.0 * rough * chr * land * (0.55 + 0.5 * mountain_t) + crag + gully - incise + n * 25.0 * smooth(-250.0, -1200.0, b);
        // The coast lift (+30 m over the first 8 m, env LIFT_AMP / LIFT_RANGE) and the ceiling are in `top_shape`. (A gentler 12 m over 40 m was
        // tried: the beach vanished and artifacts showed, so it is back at 30 / 8.)
        self.top_shape(h)
    }

    /// The last steps shared by both terrain generators: the small lift at the coast, the soft ceiling, the depth floor.
    fn top_shape(&self, mut h: f64) -> f64 {
        h += lift_amp() * smooth(0.0, lift_range(), h);
        // Soft ceiling instead of a hard clamp: a hard cut turns the highest summits into dead-flat tables.
        let (c0, c1) = (ceil_start(), ceil_peak());
        if h > c0 {
            let span = (c1 - c0).max(1.0);
            h = c0 + span * ((h - c0) / span).tanh();
        }
        h.max(-MAX_DEPTH_M)
    }

    /// Terrain v2 (env TERRAIN_V2=1): the detail on top of the world grid is a short stack of noise layers written in metres.
    /// Layer k has wavelength `lam0 / 2^k` metres and height `amp * (wavelength / lam0)^H` metres, so the first layers
    /// (about 40 km wide) carry the big shapes and each finer layer is smaller. A layer only shows when the view is fine enough
    /// for it (`octave_weight`), so the far view has two or three layers and every step of zoom adds one or two more, down to
    /// about a metre. The lower layers do not depend on the zoom, so zooming adds detail without moving anything.
    /// What the layers do depends on the place: the sea gets none (smooth), fields get low rounded layers that shrink fast,
    /// mountains (decided by the grid height) get tall ridged layers that shrink slowly, big valleys calm things down.
    fn height_v2(&self, w: &crate::worldgen::WorldGrid, d: DVec3, dg: DVec3, b: f64, land: f64, max_freq: f64) -> f64 {
        let p = v2_params();
        // The valley mask comes from a 20 km grid: look it up through a finer warp so its cell edges do not show (as in v1).
        let warp2 = |k: f64| self.noise(d.x * 70.0 + k, d.y * 70.0 - k, d.z * 70.0 + 0.5 * k) * 0.0035;
        let dv = (dg + DVec3::new(warp2(11.0), warp2(23.0), warp2(47.0))).normalize();
        let vv = w.valley_at(dv);
        let mt = smooth(900.0, 3200.0, b);
        let a0 = p.amp_field + (p.amp_mtn - p.amp_field) * mt;
        let hh = p.h_field + (p.h_mtn - p.h_field) * mt;
        let mut rel = 0.0;
        if land > 0.0 {
            let mut k = 0u32;
            loop {
                let lam = p.lam0_m * 0.5f64.powi(k as i32);
                if lam < p.min_m {
                    break;
                }
                // One unit of the noise is one metre: the point is d * radius, divided by the wavelength.
                let f = EARTH_RADIUS_M / lam;
                let wt = Self::octave_weight(f, max_freq);
                if wt <= 0.0 {
                    break;
                }
                let off = 17.3 * k as f64;
                let (px, py, pz) = self.octave_point(k, d.x * f + off, d.y * f - off, d.z * f + 0.5 * off);
                let n = self.noise(px, py, pz);
                // Rounded in the fields, ridged on mountains; both scaled to a standard deviation of 1.
                let ridged = ((1.0 - n.abs()).powi(2) - 0.635) / 0.228;
                let v = (1.0 - mt) * (n / 0.269) + mt * ridged;
                rel += a0 * (lam / p.lam0_m).powf(hh) * v * wt;
                k += 1;
            }
            rel *= land * (1.0 - 0.6 * vv);
        }
        // Soft limits, as in v1: crests bend over toward cap_up(), valleys can only cut a fraction of the way down.
        let rel = if rel > 0.0 { cap_up() * (rel / cap_up()).tanh() } else { -cap_dn() * (-rel / cap_dn()).tanh() };
        let rel = if rel < 0.0 {
            let lim = dip_frac() * b.max(1.0);
            -lim * (-rel / lim).tanh()
        } else {
            rel
        };
        let incise = 45.0 * vv * smooth(120.0, 400.0, b);
        self.top_shape(b + rel - incise)
    }

    /// Fine relief that runs down the slope of the grid: stripes of V-shaped gullies with rounded ridges between them,
    /// from about 8 km wide down to metres. Each octave is a sum of stripe waves from the lattice cells around the point
    /// (Gaussian-weighted, all lying across the slope direction), so the stripes stay continuous where cells meet and fade
    /// where they disagree. Strength grows with the slope; flat ground gets none.
    fn gullies(&self, w: &crate::worldgen::WorldGrid, d: DVec3, max_freq: f64) -> f64 {
        const R: f64 = 6_371_000.0;
        let cell = std::f64::consts::FRAC_PI_2 / w.n as f64;
        let helper = if d.x.abs() < 0.8 { DVec3::X } else { DVec3::Y };
        let t1 = d.cross(helper).normalize();
        let t2 = d.cross(t1);
        let eps = 0.6 * cell;
        let hx = (w.height_smooth((d + t1 * eps).normalize()) - w.height_smooth((d - t1 * eps).normalize())) / (2.0 * eps);
        let hy = (w.height_smooth((d + t2 * eps).normalize()) - w.height_smooth((d - t2 * eps).normalize())) / (2.0 * eps);
        let g = (hx * hx + hy * hy).sqrt();
        let slope = g / R;
        let gate = smooth(0.003, 0.08, slope);
        if gate <= 0.0 {
            return 0.0;
        }
        let down = (t1 * hx + t2 * hy) / g;
        // The slope direction is turned a little by slow noise, so gullies fan out and converge instead of running as
        // parallel combs over a whole flank.
        let ang = 0.45 * self.noise(d.x * 38.0 + 3.1, d.y * 38.0 - 1.7, d.z * 38.0 + 8.3);
        let down = down * ang.cos() + d.cross(down) * ang.sin();
        let across = d.cross(down);
        let seed = self.settings.seed;
        let mut sum = 0.0;
        let mut lambda_m = 8000.0;
        for o in 0..10u32 {
            let f = R / lambda_m;
            let wt = Self::octave_weight(f, max_freq);
            if wt > 0.0 {
                let p = d * f;
                // Slow wobble in the stripe phase makes the spacing uneven; a slow gain makes some stretches of slope
                // deeply cut and others nearly smooth.
                let wob = 2.2 * self.noise(p.x * 0.3 + 1.3 * o as f64, p.y * 0.3, p.z * 0.3 - 0.7 * o as f64);
                let gain = 0.25 + 1.1 * smooth(-0.45, 0.5, self.noise(p.x * 0.17 - 2.0, p.y * 0.17 + 1.0 * o as f64, p.z * 0.17));
                let (bx, by, bz) = ((p.x - 0.5).floor() as i64, (p.y - 0.5).floor() as i64, (p.z - 0.5).floor() as i64);
                let (mut cs, mut sn, mut wsum) = (0.0, 0.0, 0.0);
                for i in 0..2 {
                    for j in 0..2 {
                        for k in 0..2 {
                            let (cx, cy, cz) = (bx + i, by + j, bz + k);
                            let mut s = seed ^ (o as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                            for v in [cx, cy, cz] {
                                s = (s ^ v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                                s ^= s >> 31;
                            }
                            let r = |sh: u32| ((s >> sh) & 0xFFFF) as f64 / 65535.0;
                            let q = DVec3::new(cx as f64 + 0.5 + (r(0) - 0.5) * 0.9, cy as f64 + 0.5 + (r(16) - 0.5) * 0.9, cz as f64 + 0.5 + (r(32) - 0.5) * 0.9);
                            let rel = p - q;
                            let wgt = (-rel.length_squared() / 0.5).exp();
                            let phase = std::f64::consts::TAU * rel.dot(across) + wob;
                            cs += wgt * phase.cos();
                            sn += wgt * phase.sin();
                            wsum += wgt;
                        }
                    }
                }
                let (vx, vy) = (cs / wsum.max(1e-9), sn / wsum.max(1e-9));
                let m = (vx * vx + vy * vy).sqrt();
                // |sin| has a sharp V where it crosses zero (the gully) and round tops (the ridge between gullies).
                let val = vy.abs() - 0.64 * m;
                // The widest octaves (8, 4 km) show from orbit as saw teeth along belts: keep them gentle.
                let big = [0.12, 0.3, 0.6][(o as usize).min(2)] * if o < 3 { 1.0 } else { 0.0 } + if o >= 3 { 1.0 } else { 0.0 };
                sum += val * 0.10 * lambda_m * wt * gain * big;
            }
            lambda_m *= 0.5;
        }
        sum * gate
    }

    fn height_raw(&self, d: DVec3, max_freq: f64) -> f64 {
        let c = self.fbm(d, 1.4, 0.5, 8, max_freq, false);
        let e = c - self.sea();
        if e < 0.0 {
            let s = (-e / DEPTH_SPAN).clamp(0.0, 1.0);
            let mut h = -(250.0 * s + 3800.0 * s * s);
            if s > 0.35 {
                // Trenches: thin lines where a second noise crosses zero, only in the deep ocean.
                let n = self.fbm(d, 3.3, 0.5, 6, max_freq, false);
                let t = (1.0 - n.abs() / 0.06).max(0.0);
                h -= t * t * 7300.0 * smooth(0.35, 0.9, s);
            }
            return h.max(-MAX_DEPTH_M);
        }
        let r = smooth(0.0, 0.10, e);
        // Continental base: land rises gently from the coast, with broad swells and plateaus further in. Plains stay
        // low (a few hundred meters) instead of every bit of inland being highland.
        let swell = smooth(0.1, 0.5, self.fbm(d, 3.1, 0.5, 3, max_freq, false));
        // A thin beach: the land climbs about 30 m in the first sliver of land, so the sand strip is narrow and the
        // ground behind it is decisively above it, instead of a wide flat shelf where small bumps decide sand or grass.
        let low = 380.0 * smooth(0.0, 0.5, e) + 30.0 * smooth(0.0, 0.03, e) + 700.0 * swell * smooth(0.05, 0.4, e);
        let belt = smooth(0.02, 0.34, self.fbm(d, 2.6, 0.5, 4, max_freq, false) + 0.07);
        // Bend the direction a little before the mountain noises read it: ridges curve and wander instead of
        // looking like one uniform grain over the whole planet.
        let wf = Self::octave_weight(9.0, max_freq) * 0.035;
        let dw = if wf > 0.0 {
            let w = |o: f64| self.noise(d.x * 9.0 + o, d.y * 9.0 - o, d.z * 9.0 + 0.5 * o);
            (d + DVec3::new(w(5.1), w(31.4), w(71.7)) * wf).normalize()
        } else {
            d
        };
        // Macro shape: the mountain belts themselves (ridge noise at frequencies 7..56).
        let ridge = RIDGE_MEAN + self.fbm(dw, 7.0, 0.62, MACRO_RIDGE_OCTAVES, max_freq, true);
        let peaks = ((ridge - RIDGE_LOW) / RIDGE_SPAN).clamp(0.0, 1.0).powf(2.0);
        let mountain = belt * smooth(0.02, 0.22, e) * peaks; // 0 on plains .. 1 on the highest belts
        let shape = planet::blend_shape(&self.biome_weights(d, 0.0));
        let macro_h = low + MACRO_PEAK_M * self.settings.mountains * shape.mountains * mountain;
        // Detail follows the terrain TYPE, not the height: crags (sharp ridged detail) only inside the mountain
        // belts, hills mostly there too, and the plains between stay smooth with only gentle rolling.
        let rugged = smooth(0.04, 0.45, mountain);
        let crags = self.fbm_ex(dw, 7.0 * 16.0, CRAG_PERSISTENCE, 18, max_freq, true, CRAG_KNEE, CRAG_FINE_PERSISTENCE) * CRAG_AMP * rugged * self.settings.mountains;
        let hills = self.fbm_ex(dw, 30.0, HILLS_PERSISTENCE, 18, max_freq, false, HILLS_KNEE, FINE_GRAIN_PERSISTENCE) * (PLAIN_HILLS_M + (HILLS_M - PLAIN_HILLS_M) * smooth(0.04, 0.6, mountain)) * shape.hills;
        // Rolling country: soft hills a few km across, strongest on the plains (mountains have their own relief).
        let rolling = self.fbm_ex(dw, 500.0, 0.5, 14, max_freq, false, ROLL_KNEE, FINE_GRAIN_PERSISTENCE) * PLAIN_ROLL_M * (1.0 - 0.8 * smooth(0.04, 0.5, mountain)) * shape.hills;
        // Near the coast the relief may only add, never dig: otherwise flat land just above sea level gets
        // dips below zero and turns into scattered ponds with sand rims. The dig allowed grows with the land's rise.
        let relief = hills + rolling + crags;
        let relief = if relief < 0.0 { relief * smooth(0.04, 0.4, e) } else { relief };
        // Gentle shore: land right at the coast sits a little above the water and rises smoothly.
        let shore = 1.5 + 10.0 * smooth(0.0, 0.08, e);
        let mut ground = macro_h + relief * r * r;
        // Desert shapes: flat-topped mesas (the ground is cut into terraces with steep risers where a patchy
        // noise says so), and dune fields on low dry ground.
        if shape.mesas > 0.001 {
            let patches = smooth(0.05, 0.18, self.fbm(d, 40.0, 0.5, 2, max_freq, false));
            let gate = shape.mesas * patches * (1.0 - smooth(0.1, 0.5, mountain)) * smooth(120.0, 300.0, ground);
            if gate > 0.001 {
                let q = ground / MESA_STEP;
                let terraced = MESA_STEP * (q.floor() + smooth(0.7, 1.0, q - q.floor()));
                ground += (terraced - ground) * gate;
            }
        }
        let dune_gate = shape.dunes * (1.0 - smooth(0.0, 0.3, mountain)) * smooth(0.02, 0.15, e) * (1.0 - smooth(900.0, 1400.0, low));
        let dunes = if dune_gate > 0.001 { self.fbm(dw, 3500.0, 0.5, 3, max_freq, true) * DUNE_AMP * dune_gate } else { 0.0 };
        // Plains: now and then a bare rock dome rises out of the flat country (an inselberg).
        let domes = if shape.domes > 0.001 {
            let w = Self::octave_weight(700.0, max_freq);
            let n = 0.5 + 0.5 * self.noise(d.x * 700.0 + 11.0, d.y * 700.0 - 7.0, d.z * 700.0 + 3.0);
            shape.domes * w * smooth(0.78, 0.93, n) * DOME_M * (1.0 - smooth(0.1, 0.3, mountain)) * smooth(0.05, 0.2, e)
        } else {
            0.0
        };
        soft_peak((ground + dunes + domes).max(shore))
    }
}

/// Detail limit for a camera `height` above the ground (globe radii) and lens `focal_px`.
pub fn max_freq(height: f64, focal_px: f64) -> f64 {
    (focal_px / (WAVE_PX * height.max(1e-12))).clamp(1.0, MAX_FREQ_CAP)
}

/// Terrain detail limit and ground radius under the camera for a window `height_px` tall.
pub fn camera_ground(terrain: &dyn HeightSource, camera: &Camera, height_px: f64) -> (f64, f64) {
    let d = camera.eye64().normalize();
    let f = max_freq(camera.height(), Camera::focal_px(height_px));
    (f, terrain.ground_radius(d, f))
}

fn ramp(stops: &[(f64, [f32; 3])], x: f64) -> [f32; 3] {
    if x <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        if x <= w[1].0 {
            let t = ((x - w[0].0) / (w[1].0 - w[0].0)) as f32;
            return [0, 1, 2].map(|i| w[0].1[i] + (w[1].1[i] - w[0].1[i]) * t);
        }
    }
    stops[stops.len() - 1].1
}

/// Surface color from height (m) and steepness (0 flat .. 1 vertical): water shades darker with
/// depth, land goes sand, grass, forest, rock, snow, and steep slopes show bare rock.
pub fn color(h: f64, steepness: f64) -> [f32; 3] {
    color_c(h, steepness, DEFAULT_COVER)
}

/// `color` with a biome's ground cover colour in place of the forest green (the height ramp darkens it toward the
/// forest line the same way; `DEFAULT_COVER` gives back the plain `color`).
pub fn color_c(h: f64, steepness: f64, cover: [f32; 3]) -> [f32; 3] {
    color_cs(h, steepness, cover, 1.0)
}

/// `color_c` with `sandy` beaches (see `planet::beach`; 1 = the plain sand).
pub fn color_cs(h: f64, steepness: f64, cover: [f32; 3], sandy: f32) -> [f32; 3] {
    if h < 0.0 {
        return ramp(
            &[
                (0.0, [0.05, 0.40, 0.52]),
                (30.0, [0.03, 0.26, 0.48]),
                (200.0, [0.015, 0.14, 0.36]),
                (1_000.0, [0.008, 0.07, 0.24]),
                (4_000.0, [0.004, 0.03, 0.14]),
                (11_000.0, [0.002, 0.01, 0.07]),
            ],
            -h,
        );
    }
    // The ramp stops darken or brighten the biome's colour as a whole (same hue): scaling each channel on its own
    // blew the blue channel up for cold biomes and turned them lilac.
    let lum = |a: [f32; 3]| 0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2];
    let k = |a: [f32; 3]| {
        let s = lum(a) / lum(DEFAULT_COVER);
        cover.map(|c| c * s)
    };
    let beach = planet::beach(cover, sandy);
    let base = ramp(
        &[
            (0.0, beach),
            (7.0, beach.map(|x| x * 0.94)),
            (13.0, cover),
            (500.0, k([0.15, 0.34, 0.06])),
            (1_200.0, k([0.07, 0.22, 0.06])),
            (2_000.0, k([0.18, 0.27, 0.09])),
            (2_600.0, [0.33, 0.30, 0.25]),
            (3_200.0, [0.42, 0.38, 0.33]),
        ],
        h,
    );
    // `steepness` is 1 - cos(slope angle): 25 degrees = 0.09, 35 = 0.18, 45 = 0.29.
    let rock = [0.24f32, 0.20, 0.16];
    let t = (smooth(0.07, 0.34, steepness) * 0.85) as f32;
    let c = [0, 1, 2].map(|i| base[i] + (rock[i] - base[i]) * t);
    // Snow settles on high, gentler ground and slides off steep faces, so ridges show dark rock through it.
    let snow = (smooth(3_600.0, 4_900.0, h) * (1.0 - smooth(0.08, 0.36, steepness))) as f32;
    let white = [0.90f32, 0.93, 1.00];
    [0, 1, 2].map(|i| c[i] + (white[i] - c[i]) * snow)
}

/// Detail limit of the "range" height used for coloring: the mountain belts themselves, without crags.
pub const RANGE_FREQ: f64 = 54.33; // lands exactly on tile level 2: one tile lookup, no blending

/// Surface color with a zoom-independent hint of mountain ranges. `range_h` is the height from the
/// coarse (RANGE_FREQ) terrain at the same spot: it tints whole ranges grey at any zoom, so a range seen
/// from far away looks the same as when you get close (fine detail only adds slopes and crags on top).
pub fn color_in_range(h: f64, range_h: f64, steepness: f64) -> [f32; 3] {
    color_in_range_c(h, range_h, steepness, DEFAULT_COVER)
}

/// The hint over whole mountain ranges: a cool stone grey (a warm one turned salmon pink under the warm sun).
pub const RANGE_GREY: [f32; 3] = [0.33, 0.33, 0.31];
pub const RANGE_TINT: f64 = 0.6;

pub fn color_in_range_c(h: f64, range_h: f64, steepness: f64, cover: [f32; 3]) -> [f32; 3] {
    color_in_range_s(h, range_h, steepness, cover, 1.0, 0.0)
}

/// With `shift` meters added to the heights the colours are judged by (the planet's sea level: the land was
/// lowered or raised by it, but lowland should stay lowland and only real mountains go rocky and snowy). Whether
/// it is water is still decided by the true height.
pub fn color_in_range_s(h: f64, range_h: f64, steepness: f64, cover: [f32; 3], sandy: f32, shift: f64) -> [f32; 3] {
    if h < 0.0 {
        return color_c(h, steepness, cover);
    }
    let (h, range_h) = ((h + shift).max(0.0), (range_h + shift).max(0.0));
    let base = color_cs(h, steepness, cover, sandy);
    let grey = RANGE_GREY;
    let snowy = smooth(3_600.0, 4_700.0, h) as f32;
    let m = (smooth(1_300.0, 3_000.0, range_h) * RANGE_TINT) as f32 * (1.0 - snowy);
    [0, 1, 2].map(|i| base[i] + (grey[i] - base[i]) * m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mountain_ranges_get_a_grey_hint_but_plains_do_not() {
        let plain = color_in_range(150.0, 200.0, 0.0);
        let range = color_in_range(150.0, 3_000.0, 0.0); // a valley inside a high range
        assert_eq!(plain, color(150.0, 0.0));
        let spread = |c: [f32; 3]| c.iter().cloned().fold(0.0, f32::max) - c.iter().cloned().fold(1.0, f32::min);
        assert!(spread(range) < spread(plain), "range should be greyer: {range:?} vs {plain:?}");
        // The sea ignores it.
        assert_eq!(color_in_range(-500.0, 3_000.0, 0.0), color(-500.0, 0.0));
    }

    #[test]
    fn capping_detail_never_adds_detail() {
        let t = Terrain::new(3);
        let cam = Camera { yaw: 0.0, pitch: 0.0, distance: 1.001, floor: 1.0, fly: None };
        let r = TerrainRef::new(&t, &cam, 720.0);
        assert!(r.capped(200.0).max_freq <= 200.0);
        assert!(r.capped(1e12).max_freq == r.max_freq);
    }

    fn dir(i: u32) -> DVec3 {
        // Fibonacci sphere: evenly spread test directions.
        let n = 40_000.0;
        let k = i as f64 + 0.5;
        let z = 1.0 - 2.0 * k / n;
        let a = k * 2.399963229728653;
        let r = (1.0 - z * z).sqrt();
        DVec3::new(r * a.cos(), r * a.sin(), z)
    }

    /// Mountain character: slope and local relief over rugged high ground, at fine detail.
    #[test]
    #[ignore]
    fn print_relief() {
        let t = Terrain::new(2026);
        let f = 1e7;
        let r = 6_371_000.0;
        let mut slopes = Vec::new();
        let mut reliefs = Vec::new();
        let mut heights = Vec::new();
        let mut coarse_h: Vec<f64> = Vec::new();
        let n = 200_000;
        let (mut counted, mut high) = (0, 0);
        for i in 0..n {
            let k = i as f64 + 0.5;
            let z = 1.0 - 2.0 * k / n as f64;
            let a = k * 2.399963229728653;
            let rr = (1.0 - z * z).sqrt();
            let d = DVec3::new(rr * a.cos(), rr * a.sin(), z);
            counted += 1;
            // two tangent directions
            let e1 = d.cross(DVec3::Z).normalize();
            let e2 = d.cross(e1).normalize();
            let step = 500.0 / r;
            let h0 = t.height_m(d, f);
            if h0 < 1_500.0 {
                continue; // only mountain country
            }
            high += 1;
            coarse_h.push(t.height_m(d, RANGE_FREQ));
            heights.push(h0);
            let hx = t.height_m((d + e1 * step).normalize(), f);
            let hy = t.height_m((d + e2 * step).normalize(), f);
            let g = (((hx - h0) / 500.0).powi(2) + ((hy - h0) / 500.0).powi(2)).sqrt();
            slopes.push(g.atan().to_degrees());
            // relief in a 10 km radius, 16 samples
            let (mut lo, mut hi) = (h0, h0);
            for j in 0..16 {
                let ang = j as f64 * std::f64::consts::TAU / 16.0;
                let q = (d + (e1 * ang.cos() + e2 * ang.sin()) * (10_000.0 / r)).normalize();
                let h = t.height_m(q, f);
                lo = lo.min(h);
                hi = hi.max(h);
            }
            reliefs.push(hi - lo);
        }
        let q = |v: &mut Vec<f64>, p: f64| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[((v.len() - 1) as f64 * p) as usize]
        };
        println!("rugged samples: {} (of {counted} points, {high} high)", slopes.len());
        for p in [0.1, 0.5, 0.9] {
            println!("q{p}: slope {:.1} deg, relief10km {:.0} m, height {:.0} m", q(&mut slopes, p), q(&mut reliefs, p), q(&mut heights, p));
        }
        println!("max height {:.0}", q(&mut heights, 1.0));
        for p in [0.05, 0.25, 0.5, 0.75, 0.95] {
            println!("range height (freq {RANGE_FREQ}) under mountain country, q{p}: {:.0} m", q(&mut coarse_h, p));
        }
    }

    #[test]
    #[ignore]
    fn print_ridged_distribution() {
        let t = Terrain::new(2026);
        for pers in [0.55, 0.62, 0.68] {
            let mut v: Vec<f64> = (0..20_000)
                .map(|i| {
                    let k = i as f64 + 0.5;
                    let z = 1.0 - 2.0 * k / 20_000.0;
                    let a = k * 2.399963229728653;
                    let rr = (1.0 - z * z).sqrt();
                    t.fbm(DVec3::new(rr * a.cos(), rr * a.sin(), z), 112.0, pers, 18, 1e7, true)
                })
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
            println!("persistence {pers}: q01 {:.3} q10 {:.3} q50 {:.3} q90 {:.3} q99 {:.3}", q(0.01), q(0.1), q(0.5), q(0.9), q(0.99));
        }
    }

    #[test]
    #[ignore]
    fn print_stats() {
        let t = Terrain::new(2026);
        let mut hs: Vec<f64> = (0..40_000).map(|i| t.height_m(dir(i), 1e9_f64.min(MAX_FREQ_CAP))).collect();
        hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = hs.len();
        let land: Vec<f64> = hs.iter().cloned().filter(|h| *h > 0.0).collect();
        println!("land fraction {:.3}", land.len() as f64 / n as f64);
        for q in [0.0, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0] {
            println!("q{:>4}: {:>8.0}", q, hs[((n - 1) as f64 * q) as usize]);
        }
        let l = land.len();
        for q in [0.1, 0.5, 0.9, 0.99, 0.999, 1.0] {
            println!("land q{:>5}: {:>8.0}", q, land[((l - 1) as f64 * q) as usize]);
        }
    }

    #[test]
    fn same_seed_same_world_different_seed_different_world() {
        let (a, b, c) = (Terrain::new(1), Terrain::new(1), Terrain::new(2));
        let mut diff = 0;
        for i in 0..500 {
            let d = dir(i * 7);
            assert_eq!(a.height_m(d, 1e6), b.height_m(d, 1e6));
            if (a.height_m(d, 1e6) - c.height_m(d, 1e6)).abs() > 1.0 {
                diff += 1;
            }
        }
        assert!(diff > 100, "{diff}");
    }

    #[test]
    fn realistic_ranges_and_land_share() {
        let t = Terrain::new(7);
        let hs: Vec<f64> = (0..20_000).map(|i| t.height_m(dir(i * 2), 1e7)).collect();
        let min = hs.iter().cloned().fold(f64::MAX, f64::min);
        let max = hs.iter().cloned().fold(f64::MIN, f64::max);
        let land = hs.iter().filter(|h| **h > 0.0).count() as f64 / hs.len() as f64;
        assert!(min >= -MAX_DEPTH_M - 1.0 && max <= MAX_PEAK_M + 1.0, "{min} {max}");
        assert!(min < -6_000.0, "deepest {min}: needs real trenches");
        assert!(max > 4_500.0, "highest {max}: needs real mountains");
        assert!(land > 0.35 && land < 0.6, "land share {land}");
    }

    #[test]
    fn the_surface_is_continuous() {
        let t = Terrain::new(3);
        for i in 0..300 {
            let d = dir(i * 13);
            let e = (d + DVec3::new(1.0, 0.5, -0.3).normalize() * 1e-7).normalize();
            let (a, b) = (t.height_m(d, 1e6), t.height_m(e, 1e6));
            assert!((a - b).abs() < 5.0, "jump {a} -> {b}");
        }
    }

    #[test]
    fn zooming_in_only_adds_small_detail() {
        let t = Terrain::new(5);
        for i in 0..200 {
            let d = dir(i * 31);
            let coarse = t.height_m(d, 1e4);
            let fine = t.height_m(d, 2e4);
            assert!((coarse - fine).abs() < 500.0, "{coarse} vs {fine}");
        }
    }

    #[test]
    fn water_is_flat_and_land_rises() {
        let t = Terrain::new(7);
        let mut saw_sea = false;
        let mut saw_land = false;
        for i in 0..2_000 {
            let d = dir(i * 5);
            let r = t.ground_radius(d, 1e6);
            if t.height_m(d, 1e6) <= 0.0 {
                assert_eq!(r, 1.0);
                saw_sea = true;
            } else {
                assert!(r > 1.0);
                saw_land = true;
            }
        }
        assert!(saw_sea && saw_land);
    }

    #[test]
    fn a_ray_from_space_lands_on_the_surface() {
        let t = Terrain::new(7);
        for i in 0..40 {
            let target = dir(i * 900);
            let origin = target * 3.0;
            let hit = t.pick_ray(origin, -target, 1e5).expect("hit");
            let r = hit.length();
            assert!((r - t.ground_radius(hit / r, 1e5)).abs() < 1e-7, "{r}");
            assert!(hit.normalize().dot(target) > 0.9999);
        }
    }

    #[test]
    fn colors_get_darker_with_depth_and_snow_is_high() {
        assert!(color(-10_000.0, 0.0)[2] < color(-100.0, 0.0)[2]);
        assert!(color(6_000.0, 0.0)[0] > 0.85);
        assert!(color(100.0, 0.0)[1] > color(100.0, 0.0)[0], "grass is green");
        // Steep slopes at the same height look more like rock.
        assert!(color(300.0, 0.6)[0] > color(300.0, 0.0)[0]);
    }

    #[test]
    fn detail_limit_follows_zoom() {
        let focal = 869.0;
        assert!(max_freq(3.0, focal) < max_freq(0.01, focal));
        assert_eq!(max_freq(1e-12, focal), MAX_FREQ_CAP);
    }

    #[test]
    fn lowered_land_keeps_lowland_colours() {
        // Sea level -2000: land that is 2000 m up in the mesh is really lowland (grass), not snow-line rock.
        let plain = color_in_range_c(100.0, 200.0, 0.0, DEFAULT_COVER);
        let shifted = color_in_range_s(2_100.0, 2_200.0, 0.0, DEFAULT_COVER, 1.0, -2_000.0);
        assert_eq!(plain, shifted);
        // Water is still decided by the true height.
        assert_eq!(color_in_range_s(-5.0, 0.0, 0.0, DEFAULT_COVER, 1.0, 500.0), color_c(-5.0, 0.0, DEFAULT_COVER));
    }
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Std of the small crag layer in meters (before the up/down gain).
fn crag_amp() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("CRAG_STD", 600.0))
}

/// Std of the big ridge layer in meters (before the up/down gain).
fn big_amp() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("BIG_STD", 1300.0))
}

/// Gain on the positive half of the mountain relief.
fn mtn_up() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("MTN_UP", 10.0))
}

/// Gain on the negative half; negative means dips flip into low bumps.
fn mtn_down() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("MTN_DOWN", 2.0))
}

/// Gain on the positive half of the old noise term.
fn e_up() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("E_UP", 1.3))
}

/// Gain on the negative half of the old noise term.
fn e_down() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("E_DOWN", 0.6))
}

fn big_f() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("BIG_F", 60.0))
}

fn crag_f() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("CRAG_F", 112.0))
}

fn gully_k() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("GULLY_K", 0.4))
}

fn e_k() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("E_K", 0.1))
}

fn ease_start() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("EASE_START", 12000.0))
}

fn ease_span() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("EASE_SPAN", 4000.0))
}

fn cap_up() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("CAP_UP", 10000.0))
}

fn cap_dn() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("CAP_DN", 9000.0))
}

fn gain_ramp() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("RAMP", 3000.0))
}

fn stretch_start() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("STRETCH_START", 2500.0))
}

fn stretch_k() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("STRETCH_K", 1.8))
}

/// Height where the soft ceiling starts to bend the summits over, meters.
fn ceil_start() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("CEIL_START", 25_000.0).min(MAX_PEAK_M - 100.0))
}

/// The height the world terrain can never exceed (the soft ceiling levels off here), meters.
fn ceil_peak() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("PEAK_M", 30_000.0).min(MAX_PEAK_M))
}

/// Deepest a valley may cut, as a fraction of the height of the ground it is cut into.
fn dip_frac() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("DIP_FRAC", 0.55))
}

/// Largest sideways shift (meters) the coast noise may give the waterline.
fn coast_lat_m() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("COAST_LAT_M", 3000.0))
}

fn warp_k() -> [f64; 3] {
    static A: std::sync::OnceLock<[f64; 3]> = std::sync::OnceLock::new();
    *A.get_or_init(|| [env_f64("WARP1", 1.0), env_f64("WARP2", 0.4), env_f64("WARP3", 0.0)])
}

fn coast_blur_km() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("COAST_BLUR_KM", 10.0))
}

fn lift_amp() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("LIFT_AMP", 30.0))
}
fn lift_range() -> f64 {
    static A: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("LIFT_RANGE", 8.0))
}

/// Heights (m, smoothed) where the beach colour starts to fade and where it is gone: full sand up to `lo`, grass from
/// `hi`. Env `BEACH_LO` / `BEACH_HI`. (Was 4..40; the coast lift makes the first metres steep, so that left only a thin
/// strip of full sand.)
pub fn beach_range() -> (f32, f32) {
    static A: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *A.get_or_init(|| (env_f64("BEACH_LO", 10.0) as f32, env_f64("BEACH_HI", 60.0) as f32))
}

struct V2Params {
    lam0_m: f64,
    min_m: f64,
    amp_field: f64,
    h_field: f64,
    amp_mtn: f64,
    h_mtn: f64,
}

/// Terrain v2 switch (env TERRAIN_V2=1). Off by default: the old generator stays as it was.
fn v2_on() -> bool {
    static A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *A.get_or_init(|| env_f64("TERRAIN_V2", 0.0) > 0.5)
}

/// Settings of terrain v2, all in metres. `V2_LAM0_KM` is the wavelength of the first layer (the grid cannot say anything
/// finer than about 40 km), `V2_MIN_M` the finest layer; `V2_AMP_*` the height of the first layer in fields / on mountains,
/// `V2_H_*` how fast the layers shrink with their wavelength (1 = the height keeps the same ratio to the width, smaller =
/// fine layers keep more height).
fn v2_params() -> &'static V2Params {
    static A: std::sync::OnceLock<V2Params> = std::sync::OnceLock::new();
    A.get_or_init(|| V2Params {
        lam0_m: env_f64("V2_LAM0_KM", 40.0) * 1000.0,
        min_m: env_f64("V2_MIN_M", 1.0),
        amp_field: env_f64("V2_AMP_F", 80.0),
        h_field: env_f64("V2_H_F", 0.85),
        amp_mtn: env_f64("V2_AMP_M", 2600.0),
        h_mtn: env_f64("V2_H_M", 0.9),
    })
}
