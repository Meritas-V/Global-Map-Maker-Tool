//! A planet made from the ground up, not from noise: plates, collisions, uplift and water.
//!
//!  1. The sphere is cut into tectonic plates (warped Voronoi), each continental or oceanic, each drifting.
//!  2. Where plates meet, the way they move decides what happens: collisions raise mountain belts (continent against
//!     continent), coastal ranges and trenches (ocean under continent), island arcs (ocean against ocean); where they
//!     part there are rifts and mid-ocean ridges. A few hotspot chains add islands.
//!  3. The crust gets its first heights from where the continents are (blurred and warped, so coasts wander), and then
//!     uplift and water work on it for many passes: uplift pushes the ground up, stream power (water, in proportion to
//!     the area draining through a cell and the slope) cuts it down, creep rounds it. Ridges and valleys come out of that
//!     balance: long ranges with smooth valley floors and branching rivers, no noise grain.
//!  4. Sea level is set so the land fraction is what the planet settings say.
//!
//! The result is a coarse height grid (cube-sphere, 2^level cells per face edge) plus the drainage area of every cell.
//! Finer detail is added on top later (see terrain.rs); rivers and lakes come from the drainage.

use crate::erosion::{catmull, neighbours, priority_flood, resolve, spacing_tables};
use crate::pixelpaint::{face_dir, PixelId};
use crate::planet::PlanetSettings;
use crate::terrain::{Terrain, EARTH_RADIUS_M};
use glam::DVec3;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// How the world is made. The defaults are the tuned values; the preview test can override them.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub plates: usize,
    /// Passes of uplift + water.
    pub iterations: usize,
    pub flow_every: usize,
    /// Stream power strength (see erosion.rs).
    pub k: f64,
    pub creep: f64,
    /// Meters of uplift per pass at the strongest collision (times the mountains setting).
    pub uplift: f64,
    /// 0..1: one big supercontinent .. many small plates, deep rifts that split continents.
    pub fragmentation: f64,
    /// 0..1: few islands .. many microcontinents, island arcs and hotspot chains.
    pub islands: f64,
    /// Exponent of the slope weighting when water is spread to several lower neighbours (1.1 = very spread, 4+ = nearly steepest only).
    pub mfd_p: f64,
}

impl Params {
    /// The generator settings a planet's settings ask for.
    pub fn from_settings(s: &PlanetSettings) -> Params {
        Params { fragmentation: s.fragmentation.clamp(0.0, 1.0), islands: s.islands.clamp(0.0, 1.0), ..Params::default() }
    }
}

impl Default for Params {
    fn default() -> Params {
        Params { plates: 0, iterations: 90, flow_every: 6, k: 0.02, creep: 0.08, uplift: 55.0, fragmentation: 0.5, islands: 0.5, mfd_p: 2.0 }
    }
}

pub struct WorldGrid {
    pub level: u8,
    pub n: usize,
    /// Height above sea level (m), 6 faces of n x n cells.
    pub height: Vec<f32>,
    /// Drainage area (km2) of each cell.
    pub area: Vec<f32>,
    /// Which plate each cell belongs to (for looking at the result).
    pub plate: Vec<u8>,
    /// Sea level the solve ended up using, relative to its own zero (m).
    pub sea_m: f32,
    /// How much fine relief the land of each cell gets (m, amplitude of the first octave below the grid): rough where
    /// it is steep, calm in the big valleys. Worked out from the heights (`finish`).
    pub detail: Vec<f32>,
    /// 0 on ridges and hillsides .. 1 in the big valleys (from the drainage area), per cell.
    pub valley: Vec<f32>,
}

/// Bump when the generator changes what it makes, so cached worlds are not used for the new one.
pub const WORLD_VERSION: u32 = 12;
/// Grid size of the planet the app makes (2^level cells per face edge: about 20 km).
pub const WORLD_LEVEL: u8 = 9;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(s: &mut u64) -> f64 {
    (splitmix(s) >> 11) as f64 / (1u64 << 53) as f64
}

fn random_dir(s: &mut u64) -> DVec3 {
    let z = unit(s) * 2.0 - 1.0;
    let a = unit(s) * std::f64::consts::TAU;
    let r = (1.0 - z * z).sqrt();
    DVec3::new(r * a.cos(), r * a.sin(), z)
}

/// Rounds a field off: each pass pulls every cell 60 % of the way to the mean of its 8 neighbours.
fn round_off(v: &mut Vec<f32>, n: usize, level: u8, passes: usize) {
    for _ in 0..passes {
        let next: Vec<f32> = (0..v.len())
            .map(|c| {
                let s: f32 = neighbours(n, level, c).iter().map(|&m| v[m as usize]).sum();
                v[c] + 0.6 * (s / 8.0 - v[c])
            })
            .collect();
        *v = next;
    }
}

/// Water in this engine is one flat sphere at sea level, so every dip below zero would show as sea. Only the ocean
/// (the biggest body of water) and real inland seas should: smaller pockets of below-zero ground, which the sea-level
/// shift leaves behind lowlands and behind thin ridges, are filled up to just above the water.
fn fill_stray_water(h: &mut [f32], n: usize, level: u8) {
    let total = h.len();
    let mut label = vec![u32::MAX; total];
    let mut sizes: Vec<usize> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..total {
        if h[start] > 0.0 || label[start] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        let mut count = 0usize;
        label[start] = id;
        stack.push(start);
        while let Some(c) = stack.pop() {
            count += 1;
            for &m in neighbours(n, level, c).iter().take(4) {
                let m = m as usize;
                if h[m] <= 0.0 && label[m] == u32::MAX {
                    label[m] = id;
                    stack.push(m);
                }
            }
        }
        sizes.push(count);
    }
    let ocean = sizes.iter().enumerate().max_by_key(|(_, s)| **s).map(|(i, _)| i as u32);
    // Inland seas smaller than about the Caspian (a few hundred cells of 20 km) are not kept.
    let keep_cells = 700usize << (2 * (9usize.saturating_sub(level as usize)));
    // Filled to the height of the ground around the pocket (its rim), so it becomes plain, not a flat sandy patch.
    let (mut sum, mut cnt) = (vec![0.0f64; sizes.len()], vec![0u32; sizes.len()]);
    for c in 0..total {
        let l = label[c];
        if l != u32::MAX && Some(l) != ocean && sizes[l as usize] < keep_cells {
            for &m in neighbours(n, level, c).iter().take(4) {
                if h[m as usize] > 0.0 {
                    sum[l as usize] += h[m as usize] as f64;
                    cnt[l as usize] += 1;
                }
            }
        }
    }
    for c in 0..total {
        let l = label[c];
        if l != u32::MAX && Some(l) != ocean && sizes[l as usize] < keep_cells {
            let rim = if cnt[l as usize] > 0 { sum[l as usize] / cnt[l as usize] as f64 } else { 0.0 };
            h[c] = rim.max(110.0) as f32;
        }
    }
}

/// Rounds a field off where `mask` (0..1, from the cell's height) says so; land and sea only mix with their own kind,
/// so the coast does not move.
fn masked_passes(h: &mut Vec<f32>, n: usize, level: u8, passes: usize, mask: impl Fn(f32) -> f32) {
    for _ in 0..passes {
        let next: Vec<f32> = (0..h.len())
            .map(|c| {
                let w = mask(h[c]);
                if w <= 0.0 {
                    return h[c];
                }
                let land = h[c] > 0.0;
                let s: f32 = neighbours(n, level, c).iter().map(|&m| if land { h[m as usize].max(0.0) } else { h[m as usize].min(0.0) }).sum();
                let v = h[c] + 0.6 * w * (s / 8.0 - h[c]);
                if land { v.max(0.01) } else { v.min(0.0) }
            })
            .collect();
        *h = next;
    }
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fractal noise from the terrain's lattice (0 mean, about -1..1).
fn fbm(t: &Terrain, d: DVec3, f0: f64, octaves: u32) -> f64 {
    let (mut sum, mut amp, mut norm, mut f) = (0.0, 1.0, 0.0, f0);
    for o in 0..octaves {
        let off = 13.7 * o as f64;
        sum += amp * t.noise3(d.x * f + off, d.y * f - off, d.z * f + 0.5 * off);
        norm += amp;
        amp *= 0.5;
        f *= 2.0;
    }
    sum / norm
}

struct Plate {
    seed: DVec3,
    spin: DVec3,
    continental: bool,
}

pub fn cell_dir(n: usize, c: usize) -> DVec3 {
    let (face, rest) = (c / (n * n), c % (n * n));
    let (x, y) = (rest % n, rest / n);
    face_dir(face as u8, 2.0 * (x as f64 + 0.5) / n as f64 - 1.0, 2.0 * (y as f64 + 0.5) / n as f64 - 1.0)
}

/// Makes a world. `progress` gets `steps()` ticks in total.
pub fn generate(settings: &PlanetSettings, level: u8, p: Params, progress: Option<&AtomicUsize>) -> WorldGrid {
    let tick = |k: usize| {
        if let Some(pr) = progress {
            pr.fetch_add(k, Ordering::Relaxed);
        }
    };
    let t_start = std::time::Instant::now();
    let n = 1usize << level;
    let total = 6 * n * n;
    let noise = Terrain::with_settings(settings);
    let mut rng = settings.seed ^ 0x504C_4154_4553;
    let dirs: Vec<DVec3> = (0..total).map(|c| cell_dir(n, c)).collect();
    let (sx, sy) = spacing_tables(n);
    let cell_km = |c: usize| {
        let r = c % (n * n);
        0.0005 * (sx[r] + sy[r]) as f64
    };

    // 1. Plates: seeds that keep apart, continental ones until the continents cover about the land fraction asked for.
    let mut plates: Vec<Plate> = Vec::new();
    let plate_count = if p.plates > 0 { p.plates } else { (10.0 + 30.0 * p.fragmentation).round() as usize };
    let mut tries = 0;
    while plates.len() < plate_count {
        let d = random_dir(&mut rng);
        tries += 1;
        // Seeds keep apart (as far as 16 or so points on a sphere can); after many failed tries anything goes.
        let apart = (0.55 + 0.0004 * tries as f64).min(1.1);
        if plates.iter().all(|q| q.seed.dot(d) < apart) {
            plates.push(Plate { seed: d, spin: random_dir(&mut rng) * (0.4 + unit(&mut rng)), continental: false });
        }
    }
    let warp = |d: DVec3| {
        let w = DVec3::new(fbm(&noise, d, 1.7, 3), fbm(&noise, d + DVec3::new(5.0, 0.0, 0.0), 1.7, 3), fbm(&noise, d + DVec3::new(0.0, 7.0, 0.0), 1.7, 3));
        (d + w * 0.55).normalize()
    };
    let mut plate = vec![0u8; total];
    let mut counts = vec![0usize; plates.len()];
    for c in 0..total {
        let q = warp(dirs[c]);
        let (mut best, mut bd) = (0usize, f64::MIN);
        for (i, pl) in plates.iter().enumerate() {
            let s = q.dot(pl.seed);
            if s > bd {
                bd = s;
                best = i;
            }
        }
        plate[c] = best as u8;
        counts[best] += 1;
    }
    let land_target = (0.30 + 0.30 * settings.land).clamp(0.1, 0.8);
    let mut order: Vec<usize> = (0..plates.len()).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, (splitmix(&mut rng) % (i as u64 + 1)) as usize);
    }
    let mut covered = 0usize;
    for i in order {
        if (covered as f64) / (total as f64) < land_target / 0.85 {
            plates[i].continental = true;
            covered += counts[i];
        }
    }
    tick(total / 10);

    if std::env::var("WG_TIME").is_ok() { eprintln!("stage 0 at {:?}", t_start.elapsed()); }
    // 2. Boundaries: how fast the two sides approach (+) or part (-), and the distance of every cell to the nearest one.
    let mut b_conv = vec![0.0f32; total];
    let mut b_other = vec![255u8; total];
    let mut dist = vec![f32::MAX; total];
    let mut nearest = vec![u32::MAX; total];
    let mut heap: BinaryHeap<Reverse<u64>> = BinaryHeap::new();
    let key = |d: f32, c: usize| ((d.to_bits() as u64) << 32) | c as u64;
    for c in 0..total {
        let nb = neighbours(n, level, c);
        let mut best: Option<(f32, u8)> = None;
        for &m in nb.iter().take(4) {
            let m = m as usize;
            if plate[m] == plate[c] {
                continue;
            }
            let pa = &plates[plate[c] as usize];
            let pb = &plates[plate[m] as usize];
            let dir = (dirs[m] - dirs[c]).normalize();
            let rel = (pa.spin.cross(dirs[c]) - pb.spin.cross(dirs[c])).dot(dir) as f32;
            if best.is_none_or(|(r, _)| rel.abs() > r.abs()) {
                best = Some((rel, plate[m]));
            }
        }
        if let Some((rel, other)) = best {
            b_conv[c] = rel;
            b_other[c] = other;
            dist[c] = 0.0;
            nearest[c] = c as u32;
            heap.push(Reverse(key(0.0, c)));
        }
    }
    while let Some(Reverse(k)) = heap.pop() {
        let c = (k & 0xffff_ffff) as usize;
        let d = f32::from_bits((k >> 32) as u32);
        if d > dist[c] {
            continue;
        }
        for &m in neighbours(n, level, c).iter().take(4) {
            let m = m as usize;
            let nd = d + cell_km(c) as f32;
            if nd < dist[m] {
                dist[m] = nd;
                nearest[m] = nearest[c];
                heap.push(Reverse(key(nd, m)));
            }
        }
    }
    tick(total / 10);

    if std::env::var("WG_TIME").is_ok() { eprintln!("stage 1 at {:?}", t_start.elapsed()); }
    // 3. First heights: continents (blurred, with a wandering edge) over the sea floor.
    let mut cont: Vec<f32> = (0..total).map(|c| if plates[plate[c] as usize].continental { 1.0 } else { 0.0 }).collect();
    let mut tmp = cont.clone();
    let blur = (4.0 * (n as f64 / 512.0)).round().max(1.0) as usize * 12;
    for _ in 0..blur {
        for c in 0..total {
            let s: f32 = neighbours(n, level, c).iter().map(|&m| cont[m as usize]).sum();
            tmp[c] = 0.5 * cont[c] + 0.5 * s / 8.0;
        }
        std::mem::swap(&mut cont, &mut tmp);
    }
    // Microcontinents: small bits of continent set into the ocean plates (Madagascar, Japan, New Zealand...).
    let mut micro = vec![0.0f32; total];
    let pieces = (2.0 + 16.0 * p.islands) as usize;
    for _ in 0..pieces {
        let at = random_dir(&mut rng);
        let id = PixelId::from_dir(at, level);
        let centre = id.face as usize * n * n + id.y as usize * n + id.x as usize;
        let radius_km = 140.0 + 420.0 * unit(&mut rng);
        let reach = (radius_km * 1.8 / cell_km(centre)).ceil() as i64 + 1;
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let (x, y) = (id.x as i64 + dx, id.y as i64 + dy);
                if x < 0 || y < 0 || x >= n as i64 || y >= n as i64 {
                    continue;
                }
                let cc = id.face as usize * n * n + y as usize * n + x as usize;
                let dd = ((dx * dx + dy * dy) as f64).sqrt() * cell_km(centre);
                let w = (-(dd / radius_km).powi(2)).exp() as f32;
                micro[cc] = micro[cc].max(w);
            }
        }
    }
    let mut h = vec![0.0f32; total];
    let mut uplift = vec![0.0f32; total];
    // What the plate boundaries add (trenches, rifts, ridges, uplift) is kept apart and rounded off afterwards: every
    // cell takes its values from the nearest boundary cell, and neighbours near a boundary can pick different ones,
    // which leaves one-cell stripes pointing away from the boundary (the "combs").
    let mut dh = vec![0.0f32; total];
    let mut upb = vec![0.0f32; total];
    let vmax = 1.0;
    for c in 0..total {
        let d = dirs[c];
        let wander = fbm(&noise, d, 2.6, 4) * 0.30 + fbm(&noise, d, 9.0, 3) * 0.10;
        let land = smooth(0.40, 0.62, (cont[c] as f64).max(micro[c] as f64) + wander);
        // Continents rise gently toward their middle, so a sea level can cut a real coast through them.
        let inland = smooth(0.55, 1.0, cont[c] as f64 + wander);
        let mut base = -3800.0 + 4100.0 * land + 550.0 * inland;
        let mut up = 0.0;
        let base0 = base;
        let own_cont = plates[plate[c] as usize].continental || micro[c] > 0.5;
        let src = nearest[c] as usize;
        if src != u32::MAX as usize {
            let dk = dist[c] as f64;
            let conv = b_conv[src] as f64;
            // Belts differ along their length: width and strength follow slow noise at the boundary, so one collision is a
            // broad plateau here and a narrow range there, and two collisions never share the same cross-section.
            let ds = dirs[src];
            let wf = 0.6 + 0.95 * (0.5 + 0.5 * fbm(&noise, ds + DVec3::new(5.0, 7.0, 2.0), 2.4, 3)).clamp(0.0, 1.0);
            let sf = 0.7 + 0.7 * (0.5 + 0.5 * fbm(&noise, ds + DVec3::new(1.0, 8.0, 6.0), 3.1, 3)).clamp(0.0, 1.0);
            let other = b_other[src];
            let other_cont = if plate[c] == plate[src] { plates[other as usize].continental } else { plates[plate[src] as usize].continental };
            if conv > 0.0 {
                let s = (conv / vmax).clamp(0.0, 1.0);
                match (own_cont, other_cont) {
                    (true, true) => up = 1.4 * sf * s * (-(dk / (520.0 * wf)).powi(2)).exp(),
                    (true, false) => up = 0.55 * sf * s * (-(dk / (200.0 * wf)).powi(2)).exp(),
                    (false, true) => base -= 5200.0 * s * (-(dk / 90.0).powi(2)).exp(),
                    (false, false) => {
                        let over = plate[c] < other;
                        if over {
                            up = (1.0 + 0.8 * p.islands) * sf * s * (-((dk - 220.0 * wf) / (190.0 * wf)).powi(2)).exp();
                        } else {
                            base -= 5200.0 * s * (-(dk / 90.0).powi(2)).exp();
                        }
                    }
                }
            } else {
                let s = (-conv / vmax).clamp(0.0, 1.0);
                if own_cont {
                    base -= (700.0 + 2800.0 * p.fragmentation) * s * (-(dk / (170.0 + 120.0 * p.fragmentation)).powi(2)).exp();
                } else {
                    base += 1700.0 * s * (-(dk / 450.0).powi(2)).exp();
                }
            }
        }
        h[c] = base0 as f32;
        dh[c] = (base - base0) as f32;
        upb[c] = up as f32;
        // Broad highlands and basins inland (shields, plateaus), so the plains are not one flat sheet.
        if own_cont {
            let hi = smooth(0.15, 0.75, 0.5 + 0.5 * fbm(&noise, d + DVec3::new(3.0, 1.0, 2.0), 3.2, 4));
            let hills = smooth(0.2, 0.8, 0.5 + 0.5 * fbm(&noise, d + DVec3::new(9.0, 4.0, 1.0), 7.5, 3));
            uplift[c] += ((0.2 * hi + 0.16 * hills) * land) as f32;
        }
    }
    round_off(&mut dh, n, level, 4);
    round_off(&mut upb, n, level, 4);
    for c in 0..total {
        h[c] += dh[c];
        // Uneven uplift: belts are not the same height all along.
        uplift[c] += upb[c] * (0.7 + 0.6 * (0.5 + 0.5 * fbm(&noise, dirs[c], 5.0, 3))) as f32;
    }
    // Hotspot chains: a line of islands along the way the plate drifts.
    for _ in 0..(3.0 + 14.0 * p.islands) as usize {
        let start = random_dir(&mut rng);
        let spin = random_dir(&mut rng);
        let mut at = start;
        // Chains differ: length, how far apart the islands are, how big, and some links are missing (not every
        // hotspot pierces the crust), so they do not read as a row of identical dots.
        let links = 4 + (unit(&mut rng) * 6.0) as usize;
        let step = 0.045 + 0.06 * unit(&mut rng);
        let scale = 0.7 + 0.8 * unit(&mut rng);
        let mut bend = random_dir(&mut rng) * 0.25;
        for i in 0..links {
            let skip = unit(&mut rng) < 0.3;
            let size = 110.0 * scale * (1.0 - i as f64 / (links as f64 + 2.0)) * (0.65 + 0.7 * unit(&mut rng));
            if skip {
                at = (at + (spin + bend).cross(at) * step * (0.6 + 0.8 * unit(&mut rng))).normalize();
                continue;
            }
            let jit = DVec3::new(unit(&mut rng) - 0.5, unit(&mut rng) - 0.5, unit(&mut rng) - 0.5) * step * 0.8;
            let id = PixelId::from_dir((at + jit).normalize(), level);
            let c = id.face as usize * n * n + id.y as usize * n + id.x as usize;
            let r_cells = (size / cell_km(c)).ceil() as i64 + 2;
            let (fx, fy) = (id.x as i64, id.y as i64);
            for dy in -r_cells..=r_cells {
                for dx in -r_cells..=r_cells {
                    let (x, y) = (fx + dx, fy + dy);
                    if x < 0 || y < 0 || x >= n as i64 || y >= n as i64 {
                        continue;
                    }
                    let cc = id.face as usize * n * n + y as usize * n + x as usize;
                    let dd = ((dx * dx + dy * dy) as f64).sqrt() * cell_km(c);
                    uplift[cc] += (0.9 * (-(dd / size).powi(2)).exp()) as f32;
                }
            }
            bend = (bend + random_dir(&mut rng) * 0.12).clamp_length_max(0.4);
            at = (at + (spin + bend).cross(at) * step * (0.6 + 0.8 * unit(&mut rng))).normalize();
        }
    }
    tick(total / 10);

    if std::env::var("WG_TIME").is_ok() { eprintln!("stage 2 at {:?}", t_start.elapsed()); }
    // Sea level before the solve: the land fraction asked for (uplift will add some land afterwards).
    {
        // What the heights will roughly be after the uplift (water takes about two thirds of it back again).
        let rise = 0.33 * p.iterations as f32 * (p.uplift * settings.mountains.clamp(0.2, 2.0)) as f32;
        let mut sorted: Vec<f32> = (0..total).map(|c| h[c] + rise * uplift[c] + 0.5 * p.iterations as f32 * (h[c] > 0.0) as u8 as f32).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let sea0 = sorted[((1.0 - land_target) * (total as f64 - 1.0)) as usize];
        for v in h.iter_mut() {
            *v -= sea0;
        }
    }

    let frac = |h: &[f32]| h.iter().filter(|v| **v > 0.0).count() as f64 / h.len() as f64;
    if std::env::var("WG_TIME").is_ok() { eprintln!("land before solve {:.3}", frac(&h)); }
    // 4. Uplift against water.
    let up_m = (p.uplift * settings.mountains.clamp(0.2, 2.0)) as f32;
    let mut area = vec![0.0f32; total];
    let mut flow = priority_flood(&h, n, level);
    let per_iter = total / 10 * 6 / p.iterations.max(1);
    let mfd_p: f32 = std::env::var("MFD_P").ok().and_then(|v| v.parse().ok()).unwrap_or(p.mfd_p as f32);
    for it in 0..p.iterations {
        for c in 0..total {
            h[c] += up_m * uplift[c];
            // A little uplift everywhere on land keeps the plains draining.
            if h[c] > 0.0 {
                h[c] += 1.0;
            }
        }
        if it % p.flow_every == 0 {
            flow = priority_flood(&h, n, level);
            for c in 0..total {
                let r = c % (n * n);
                area[c] = (sx[r] as f64 * sy[r] as f64 / 1.0e6) as f32;
            }
            // Drainage area: each cell passes its water on to all lower neighbours in proportion to the slope (Freeman's
            // multiple flow directions), not just to the steepest one. Single-direction routing runs rivers along the
            // grid's 8 directions and draws staircases on diagonals; spreading the flow lets channels bend.
            let mut pos = vec![0u32; total];
            for (i, &c) in flow.order.iter().enumerate() {
                pos[c as usize] = i as u32;
            }
            for &c in flow.order.iter().rev() {
                let c = c as usize;
                let r = flow.receiver[c];
                if r == u32::MAX {
                    continue;
                }
                let a = area[c];
                let (mut w, mut tot) = ([0.0f32; 8], 0.0f32);
                let nb = neighbours(n, level, c);
                for (k, &m) in nb.iter().enumerate() {
                    if pos[m] >= pos[c] {
                        continue;
                    }
                    let dist = if k < 4 { 1.0 } else { std::f32::consts::SQRT_2 };
                    let drop = (h[c] - h[m]).max(0.0) + 1e-3;
                    w[k] = (drop / dist).powf(mfd_p);
                    tot += w[k];
                }
                if tot <= 0.0 {
                    area[r as usize] += a;
                    continue;
                }
                for (k, &m) in nb.iter().enumerate() {
                    if w[k] > 0.0 {
                        area[m] += a * w[k] / tot;
                    }
                }
            }
        }
        for &c in flow.order.iter() {
            let c = c as usize;
            let r = flow.receiver[c];
            if r == u32::MAX || h[c] <= 0.0 {
                continue;
            }
            let hr = h[r as usize].max(0.0);
            let f = (p.k * (area[c] as f64).sqrt() / cell_km(c)) as f32;
            h[c] = ((h[c] + f * hr) / (1.0 + f)).max(0.5);
        }
        let mut next = h.clone();
        for c in 0..total {
            if h[c] <= 0.0 {
                continue;
            }
            let s: f32 = neighbours(n, level, c).iter().map(|&m| h[m as usize].max(0.0)).sum();
            next[c] = (h[c] + p.creep as f32 * (s / 8.0 - h[c])).max(0.5);
        }
        h = next;
        for v in h.iter_mut() {
            *v = v.clamp(-11_000.0, crate::terrain::MAX_PEAK_M as f32 * 1.05);
        }
        tick(per_iter);
    }

    if std::env::var("WG_TIME").is_ok() { eprintln!("stage 3 at {:?}", t_start.elapsed()); }
    if std::env::var("WG_TIME").is_ok() { eprintln!("land after solve {:.3}", frac(&h)); }
    // Grid-aligned drainage leaves combs of one-cell channels; a few strong rounding passes on the land take them out.
    let passes: usize = std::env::var("POSTSMOOTH").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    for _ in 0..passes {
        let mut next = h.clone();
        for c in 0..total {
            if h[c] <= 0.0 {
                // The sea floor gets the same rounding among its own kind (the coast stays where it is).
                let s: f32 = neighbours(n, level, c).iter().map(|&m| h[m as usize].min(0.0)).sum();
                next[c] = (h[c] + 0.6 * (s / 8.0 - h[c])).min(0.0);
                continue;
            }
            let s: f32 = neighbours(n, level, c).iter().map(|&m| h[m as usize].max(0.0)).sum();
            next[c] = (h[c] + 0.6 * (s / 8.0 - h[c])).max(0.5);
        }
        h = next;
    }
    // 5. Sea level for the land fraction asked for.
    let mut sorted = h.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sea = sorted[((1.0 - land_target) * (total as f64 - 1.0)) as usize].clamp(-1000.0, 1000.0);
    for v in h.iter_mut() {
        *v -= sea;
    }
    fill_stray_water(&mut h, n, level);
    // The fill leaves little steps at its edges: round the low land off (the beach and plains colours start low).
    masked_passes(&mut h, n, level, 10, |h| if h > 0.0 { (1.0 - smooth(100.0, 400.0, h as f64)) as f32 } else { 0.0 });
    // Selective smoothing: each pass acts where its mask says (the depth is true depth now that the sea is at zero).
    // Sea floor: nothing important lives down there, so round it off hard, more the deeper it is.
    masked_passes(&mut h, n, level, 24, |h| smooth(-30.0, -250.0, h as f64) as f32);
    // The deep ocean is one dark colour anyway; squeeze its depth range so ridges and trenches are gentle, not lines.
    for v in h.iter_mut() {
        if *v < -600.0 {
            *v = -600.0 + (*v + 600.0) * 0.85;
        }
    }
    // Coast band: a light pass on both sides so a few metres of bump near sea level do not move the shoreline by km.
    masked_passes(&mut h, n, level, 3, |h| (0.5 * (1.0 - smooth(0.0, 200.0, h.abs() as f64))) as f32);
    tick(total / 10);
    let _ = EARTH_RADIUS_M;
    let mut grid = WorldGrid { level, n, height: h, area, plate, sea_m: sea, detail: Vec::new(), valley: Vec::new() };
    grid.finish();
    grid
}

/// Roughly how many ticks `generate` adds to its progress counter.
pub fn steps(level: u8) -> usize {
    let total = 6usize << (2 * level);
    total / 10 * 3 + total / 10 * 6 + total / 10
}

impl WorldGrid {
    /// Works out the fine-relief map from the heights and the drainage.
    fn finish(&mut self) {
        let (n, level) = (self.n, self.level);
        let total = 6 * n * n;
        let (sx, sy) = spacing_tables(n);
        let mut detail = vec![0.0f32; total];
        self.valley = self.area.iter().map(|a| smooth(2.6, 4.8, (a.max(1.0) as f64).log10()) as f32).collect();
        // A river is one cell wide on this grid; a valley is wider. Spread the mask (then push it back up so the middle of
        // a river still counts as full valley), otherwise the detail layer follows the grid's cell edges.
        if self.valley.len() == total {
            round_off(&mut self.valley, n, level, 3);
            for v in self.valley.iter_mut() {
                *v = (*v * 2.4).min(1.0);
            }
        }
        for c in 0..total {
            let h = self.height[c];
            if h <= 0.0 {
                continue;
            }
            let r = c % (n * n);
            let mut slope = 0.0f32;
            for (k, m) in neighbours(n, level, c).iter().take(4).enumerate() {
                let dist = if k < 2 { sx[r] } else { sy[r] };
                slope = slope.max((h - self.height[*m]).abs() / dist);
            }
            let amp = (15.0 + 245.0 * smooth(0.04, 0.30, slope as f64)) * (1.0 - 0.8 * self.valley[c] as f64);
            detail[c] = amp as f32;
        }
        self.detail = detail;
    }

    /// Catmull-Rom through the 4 x 4 nearest cell centers: smooth over cell and face borders.
    fn smooth_sample(&self, v: &[f32], d: DVec3) -> f64 {
        let id = PixelId::from_dir(d, self.level);
        let (fx, fy) = id.frac_in(d);
        let (px, py) = (fx - 0.5, fy - 0.5);
        let (ix, iy) = (id.x as i64 + px.floor() as i64, id.y as i64 + py.floor() as i64);
        let (wx, wy) = (catmull(px - px.floor()), catmull(py - py.floor()));
        let face = id.face as usize;
        let mut sum = 0.0f64;
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for (j, wj) in wy.iter().enumerate() {
            for (i, wi) in wx.iter().enumerate() {
                let c = v[resolve(self.n, self.level, face, ix + i as i64 - 1, iy + j as i64 - 1)] as f64;
                sum += wi * wj * c;
                // The four cells the point is between.
                if (1..=2).contains(&i) && (1..=2).contains(&j) {
                    lo = lo.min(c);
                    hi = hi.max(c);
                }
            }
        }
        // A cubic overshoots next to a sharp step (a high coast over deep sea): it would ring above and below the two
        // levels and draw stripes of land into the water. Never leave the range of the cells it is between.
        sum.clamp(lo, hi)
    }

    /// Bilinear between the 4 nearest cell centers (for values that need no more than that).
    fn linear_sample(&self, v: &[f32], d: DVec3) -> f64 {
        let id = PixelId::from_dir(d, self.level);
        let (fx, fy) = id.frac_in(d);
        let (px, py) = (fx - 0.5, fy - 0.5);
        let (ix, iy) = (id.x as i64 + px.floor() as i64, id.y as i64 + py.floor() as i64);
        let (tx, ty) = (px - px.floor(), py - py.floor());
        let face = id.face as usize;
        let at = |x: i64, y: i64| v[resolve(self.n, self.level, face, x, y)] as f64;
        let top = at(ix, iy) * (1.0 - tx) + at(ix + 1, iy) * tx;
        let bottom = at(ix, iy + 1) * (1.0 - tx) + at(ix + 1, iy + 1) * tx;
        top * (1.0 - ty) + bottom * ty
    }

    /// The smooth height (m above the grid's sea) in a direction.
    pub fn height_smooth(&self, d: DVec3) -> f64 {
        self.smooth_sample(&self.height, d)
    }

    /// Amplitude of the fine relief here (m).
    pub fn detail_at(&self, d: DVec3) -> f64 {
        self.linear_sample(&self.detail, d).max(0.0)
    }

    /// Where big rivers run: 0 on ridges and hillsides .. 1 in the big valleys (from the drainage area).
    pub fn valley_at(&self, d: DVec3) -> f64 {
        self.smooth_sample(&self.valley, d).clamp(0.0, 1.0)
    }

    /// Saves the world (heights and drainage) in a plain binary file.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut out = Vec::with_capacity(16 + self.height.len() * 8);
        out.extend_from_slice(b"GMW1");
        out.push(self.level);
        out.extend_from_slice(&self.sea_m.to_le_bytes());
        for v in self.height.iter().chain(self.area.iter()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, path)
    }

    /// Reads a saved world; None if the file is missing or is not one this version can use.
    pub fn load(path: &std::path::Path, level: u8) -> Option<WorldGrid> {
        let bytes = std::fs::read(path).ok()?;
        let n = 1usize << level;
        let total = 6 * n * n;
        if bytes.len() != 9 + total * 8 || &bytes[..4] != b"GMW1" || bytes[4] != level {
            return None;
        }
        let sea_m = f32::from_le_bytes(bytes[5..9].try_into().ok()?);
        let floats: Vec<f32> = bytes[9..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut grid = WorldGrid { level, n, height: floats[..total].to_vec(), area: floats[total..].to_vec(), plate: vec![0; total], sea_m, detail: Vec::new(), valley: Vec::new() };
        grid.finish();
        Some(grid)
    }

    /// Where the world for these settings is kept.
    pub fn cache_path(root: &std::path::Path, settings: &PlanetSettings, level: u8) -> std::path::PathBuf {
        let p = Params::from_settings(settings);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in [
            settings.seed,
            settings.land.to_bits(),
            settings.mountains.to_bits(),
            p.fragmentation.to_bits(),
            p.islands.to_bits(),
            level as u64,
            WORLD_VERSION as u64,
            p.iterations as u64,
            p.k.to_bits(),
            p.uplift.to_bits(),
        ] {
            h ^= x;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        root.join(format!("world_{h:016x}.bin"))
    }

    /// The world for these settings: from the cache if it is there, else made (and kept for next time).
    pub fn load_or_make(root: &std::path::Path, settings: &PlanetSettings, level: u8, progress: Option<&AtomicUsize>) -> WorldGrid {
        let path = WorldGrid::cache_path(root, settings, level);
        if let Some(g) = WorldGrid::load(&path, level) {
            if let Some(p) = progress {
                p.fetch_add(steps(level), Ordering::Relaxed);
            }
            return g;
        }
        let g = generate(settings, level, Params::from_settings(settings), progress);
        let _ = g.save(&path);
        g
    }

    /// Height of the nearest cell (preview use).
    pub fn height_at(&self, d: DVec3) -> f64 {
        let id = PixelId::from_dir(d, self.level);
        self.height[id.face as usize * self.n * self.n + id.y as usize * self.n + id.x as usize] as f64
    }

    pub fn plate_at(&self, d: DVec3) -> u8 {
        let id = PixelId::from_dir(d, self.level);
        self.plate[id.face as usize * self.n * self.n + id.y as usize * self.n + id.x as usize]
    }

    pub fn area_at(&self, d: DVec3) -> f64 {
        let id = PixelId::from_dir(d, self.level);
        self.area[id.face as usize * self.n * self.n + id.y as usize * self.n + id.x as usize] as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> WorldGrid {
        generate(&PlanetSettings::default(), 5, Params { iterations: 20, ..Params::default() }, None)
    }

    #[test]
    fn a_world_has_land_and_sea_in_the_right_proportion() {
        let g = small();
        let land = g.height.iter().filter(|h| **h > 0.0).count() as f64 / g.height.len() as f64;
        assert!((land - 0.45).abs() < 0.06, "land fraction {land}");
    }

    #[test]
    fn the_same_seed_gives_the_same_world() {
        let a = small();
        let b = small();
        assert_eq!(a.height, b.height);
        let c = generate(&PlanetSettings { seed: 99, ..PlanetSettings::default() }, 5, Params { iterations: 20, ..Params::default() }, None);
        assert_ne!(a.height, c.height);
    }

    #[test]
    fn heights_stay_within_the_planets_limits() {
        let g = small();
        let (lo, hi) = g.height.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        assert!(lo >= -12_500.0 && hi <= 9_500.0, "{lo} .. {hi}");
        assert!(hi > 600.0, "there must be mountains: {hi}");
    }

    #[test]
    fn more_mountains_setting_gives_higher_peaks() {
        let low = generate(&PlanetSettings { mountains: 0.4, ..PlanetSettings::default() }, 5, Params { iterations: 30, ..Params::default() }, None);
        let high = generate(&PlanetSettings { mountains: 1.8, ..PlanetSettings::default() }, 5, Params { iterations: 30, ..Params::default() }, None);
        let top = |g: &WorldGrid| g.height.iter().cloned().fold(f32::MIN, f32::max);
        assert!(top(&high) > top(&low) + 300.0, "{} vs {}", top(&high), top(&low));
    }

    #[test]
    fn a_saved_world_loads_back_the_same() {
        let g = small();
        let dir = std::env::temp_dir().join(format!("gmm_world_test_{}", std::process::id()));
        let path = dir.join("w.bin");
        g.save(&path).unwrap();
        let back = WorldGrid::load(&path, 5).expect("loads");
        assert_eq!(back.height, g.height);
        assert_eq!(back.area, g.area);
        assert_eq!(back.detail, g.detail);
        assert!(WorldGrid::load(&path, 6).is_none(), "another level is not this file");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_smooth_height_follows_the_cells_and_has_no_jumps() {
        let g = small();
        let mut worst = 0.0f64;
        for k in 0..3000 {
            let a = DVec3::new((k as f64 * 0.37).sin(), (k as f64 * 0.91).cos(), (k as f64 * 1.3).sin() + 0.1).normalize();
            let b = (a + DVec3::new(1.0, -0.5, 0.3).normalize() * 1e-6).normalize();
            worst = worst.max((g.height_smooth(a) - g.height_smooth(b)).abs());
        }
        assert!(worst < 1.0, "jump of {worst} m over a 6 m step");
    }

    /// Flat maps of the generated world: `LEVEL=9 ITERS=90 K=0.02 UPLIFT=55 cargo test --release worldgen_preview --
    /// --ignored --nocapture`, then notes/previews/_world_*.ppm (plates, height).
    #[test]
    #[ignore]
    fn worldgen_preview() {
        let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(d);
        let level = env("LEVEL", 8.0) as u8;
        let defaults = Params::default();
        let params = Params {
            plates: env("PLATES", defaults.plates as f64) as usize,
            iterations: env("ITERS", defaults.iterations as f64) as usize,
            flow_every: defaults.flow_every,
            k: env("K", defaults.k),
            creep: env("CREEP", defaults.creep),
            uplift: env("UPLIFT", defaults.uplift),
            fragmentation: env("FRAG", defaults.fragmentation),
            islands: env("ISLANDS", defaults.islands),
            mfd_p: env("MFD_P", defaults.mfd_p),
        };
        let settings = PlanetSettings { seed: env("SEED", 2026.0) as u64, ..PlanetSettings::default() };
        let t0 = std::time::Instant::now();
        let g = generate(&settings, level, params, None);
        println!("world level {level}: {:?}, sea shift {:.0} m", t0.elapsed(), g.sea_m);
        let land = g.height.iter().filter(|h| **h > 0.0).count() as f64 / g.height.len() as f64;
        let top = g.height.iter().cloned().fold(f32::MIN, f32::max);
        println!("land {:.1} %, highest {:.0} m", land * 100.0, top);
        let (w, hgt) = (1536usize, 768usize);
        let mut shaded = vec![0u8; w * hgt * 3];
        let mut plates = vec![0u8; w * hgt * 3];
        let dir_of = |i: usize, j: usize| {
            let lon = (i as f64 / w as f64) * std::f64::consts::TAU - std::f64::consts::PI;
            let lat = (0.5 - j as f64 / hgt as f64) * std::f64::consts::PI;
            DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
        };
        for j in 0..hgt {
            for i in 0..w {
                let d = dir_of(i, j);
                let h = g.height_at(d);
                let e = g.height_at(dir_of((i + 1).min(w - 1), j));
                let s = g.height_at(dir_of(i, (j + 1).min(hgt - 1)));
                let shade = (0.85 + ((h - e) + (s - h)) / 1100.0).clamp(0.3, 1.5);
                let col = if h <= 0.0 {
                    [10.0, 40.0 + (h / 70.0).max(-30.0), 100.0 + (h / 90.0).max(-60.0)]
                } else {
                    let green = [55.0, 125.0, 55.0];
                    let dry = [170.0, 150.0, 80.0];
                    let rock = [125.0, 110.0, 100.0];
                    let snow = [240.0, 240.0, 245.0];
                    let a = |x: f64, y: f64, t: f64| x + (y - x) * t;
                    let (m1, m2, m3) = (smooth(0.0, 1200.0, h), smooth(1200.0, 2800.0, h), smooth(3600.0, 5200.0, h));
                    [0, 1, 2].map(|c| a(a(a(green[c], dry[c], m1), rock[c], m2), snow[c], m3)).into()
                };
                let mut col: [f64; 3] = col;
                if h > 0.0 && g.area_at(d) > 40_000.0 {
                    let t = ((g.area_at(d) - 40_000.0) / 400_000.0).clamp(0.0, 1.0);
                    col = [col[0] * (1.0 - 0.7 * t) + 30.0 * t, col[1] * (1.0 - 0.7 * t) + 80.0 * t, col[2] * (1.0 - 0.7 * t) + 220.0 * t];
                }
                let sh = if h <= 0.0 { 1.0 } else { shade };
                for c in 0..3 {
                    shaded[(j * w + i) * 3 + c] = (col[c] * sh).clamp(0.0, 255.0) as u8;
                }
                let pid = g.plate_at(d) as f64;
                let pc = [(pid * 67.0) % 200.0 + 40.0, (pid * 131.0) % 200.0 + 40.0, (pid * 53.0) % 200.0 + 40.0];
                for c in 0..3 {
                    plates[(j * w + i) * 3 + c] = pc[c] as u8;
                }
            }
        }
        for (name, px) in [("height", shaded), ("plates", plates)] {
            let mut out = format!("P6\n{w} {hgt}\n255\n").into_bytes();
            out.extend(px);
            let tag = std::env::var("TAG").unwrap_or_default();
            std::fs::write(format!("notes/previews/_world_{name}{tag}.ppm"), out).unwrap();
        }
    }
}

#[cfg(test)]
mod roughness_probe {
    use super::*;

    /// Cell-scale roughness of the land (how much a cell differs from the mean of its neighbours), per jitter strength.
    #[test]
    #[ignore]
    fn drainage_jitter_roughness() {
        let level = 7u8;
        for jit in [0.0f32, 0.2, 0.6] {
            crate::erosion::JITTER_BITS.store(jit.to_bits(), std::sync::atomic::Ordering::Relaxed);
            let g = generate(&PlanetSettings::default(), level, Params::default(), None);
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for c in 0..g.height.len() {
                if g.height[c] > 150.0 {
                    let s: f32 = neighbours(g.n, level, c).iter().map(|&m| g.height[m as usize]).sum();
                    sum += (g.height[c] - s / 8.0).abs() as f64;
                    cnt += 1;
                }
            }
            println!("jitter {jit}: land roughness {:.2} m over {cnt} cells", sum / cnt as f64);
        }
        crate::erosion::JITTER_BITS.store(0.6f32.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }
}
