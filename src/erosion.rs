//! The cube-sphere grid and the water flow on it: cell neighbours across face edges, cell sizes, and the flood
//! that gives every land cell a receiver (the neighbour water leaves it by) and an order in which receivers come
//! before their donors. worldgen.rs builds the planet on top of this.

use crate::pixelpaint::{face_dir, PixelId};
use crate::terrain::EARTH_RADIUS_M;
use glam::DVec3;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Water leaves flat ground by this much slope per cell (meters): filled basins still drain.
const EPS: f32 = 0.01;

#[inline]
pub(crate) fn cell_index(n: usize, face: usize, x: usize, y: usize) -> usize {
    face * n * n + y * n + x
}

/// The cell a face coordinate pair (cells, may lie outside 0..n by a little) belongs to.
pub(crate) fn resolve(n: usize, level: u8, face: usize, x: i64, y: i64) -> usize {
    if x >= 0 && y >= 0 && (x as usize) < n && (y as usize) < n {
        return cell_index(n, face, x as usize, y as usize);
    }
    let (u, v) = (2.0 * (x as f64 + 0.5) / n as f64 - 1.0, 2.0 * (y as f64 + 0.5) / n as f64 - 1.0);
    let id = PixelId::from_dir(face_dir(face as u8, u, v), level);
    cell_index(n, id.face as usize, id.x as usize, id.y as usize)
}

const NB: [(i64, i64); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];

/// The 8 neighbours of a cell (across a face edge too): the 4 straight ones first.
pub(crate) fn neighbours(n: usize, level: u8, c: usize) -> [usize; 8] {
    let (face, rest) = (c / (n * n), c % (n * n));
    let (x, y) = (rest % n, rest / n);
    let mut out = [0usize; 8];
    for (k, (dx, dy)) in NB.iter().enumerate() {
        out[k] = resolve(n, level, face, x as i64 + dx, y as i64 + dy);
    }
    out
}

/// Cell width in meters along x and y, by position in a face (the same on all 6 faces).
pub(crate) fn spacing_tables(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut sx = vec![0.0f32; n * n];
    let mut sy = vec![0.0f32; n * n];
    let half = 1.0 / n as f64; // half a cell in face coordinates (-1..1 spans n cells)
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (2.0 * (x as f64 + 0.5) / n as f64 - 1.0, 2.0 * (y as f64 + 0.5) / n as f64 - 1.0);
            let ang = |a: DVec3, b: DVec3| (2.0 * ((a - b).length() / 2.0).min(1.0).asin()) * EARTH_RADIUS_M;
            sx[y * n + x] = ang(face_dir(0, u - half, v), face_dir(0, u + half, v)) as f32;
            sy[y * n + x] = ang(face_dir(0, u, v - half), face_dir(0, u, v + half)) as f32;
        }
    }
    (sx, sy)
}

/// Land cells in the order water reaches them from the sea (receivers first), with each cell's receiver.
/// Strength of the per-cell randomness in the choice of receiver (f32 bits). Tests change it to compare.
pub static JITTER_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x3F19_999A); // 0.6

#[derive(Debug)]
pub(crate) struct Flow {
    pub order: Vec<u32>,
    pub receiver: Vec<u32>,
}

/// Priority-flood from the sea (cells at or below 0) upward: every cell gets a way out, basins are filled in the
/// bookkeeping (not in `h`), and the order it comes out in is a valid order for water.
pub(crate) fn priority_flood(h: &[f32], n: usize, level: u8) -> Flow {
    let total = h.len();
    let mut receiver = vec![u32::MAX; total];
    let mut filled = h.to_vec();
    let mut seen = vec![false; total];
    let mut order = Vec::with_capacity(total);
    // Keys: height (shifted to be positive, as f32 bits, which sort like the numbers) and the cell.
    let key = |height: f32, c: usize| ((height + 20_000.0).to_bits() as u64) << 32 | c as u64;
    let mut heap: BinaryHeap<Reverse<u64>> = BinaryHeap::new();
    for c in 0..total {
        if h[c] <= 0.0 {
            seen[c] = true;
            heap.push(Reverse(key(h[c], c)));
        }
    }
    while let Some(Reverse(k)) = heap.pop() {
        let c = (k & 0xffff_ffff) as usize;
        order.push(c as u32);
        for nb in neighbours(n, level, c) {
            if seen[nb] {
                continue;
            }
            seen[nb] = true;
            receiver[nb] = c as u32;
            filled[nb] = filled[nb].max(filled[c] + EPS);
            heap.push(Reverse(key(filled[nb], nb)));
        }
    }
    // The cell that first reached a cell is not where its water goes: that makes straight parallel channels along the
    // grid. Each cell sends its water to its steepest way down among the neighbours that came out before it, with a
    // little per-cell randomness (a cheap stand-in for multiple flow directions) so channels are not locked to the
    // grid's 8 directions.
    let mut pos = vec![0u32; total];
    for (i, &c) in order.iter().enumerate() {
        pos[c as usize] = i as u32;
    }
    for c in 0..total {
        if receiver[c] == u32::MAX {
            continue;
        }
        let mut best = (receiver[c], f32::MIN);
        for (k, nb) in neighbours(n, level, c).into_iter().enumerate() {
            if pos[nb] >= pos[c] {
                continue;
            }
            let dist = if k < 4 { 1.0 } else { std::f32::consts::SQRT_2 };
            let mut s = (c as u64 * 8 + k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            s ^= s >> 29;
            let jitter = 1.0 + f32::from_bits(JITTER_BITS.load(std::sync::atomic::Ordering::Relaxed)) * ((s.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f32 / 16_777_216.0);
            let score = (filled[c] - filled[nb]).max(1e-4) / dist * jitter;
            if score > best.1 {
                best = (nb as u32, score);
            }
        }
        receiver[c] = best.0;
    }
    Flow { order, receiver }
}

/// Catmull-Rom weights for the 4 samples around a position `t` (0..1) between the middle two.
pub(crate) fn catmull(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [(-t3 + 2.0 * t2 - t) * 0.5, (3.0 * t3 - 5.0 * t2 + 2.0) * 0.5, (-3.0 * t3 + 4.0 * t2 + t) * 0.5, (t3 - t2) * 0.5]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_are_mutual_across_faces() {
        let (n, level) = (16usize, 4u8);
        let mut bad = 0;
        for c in 0..6 * n * n {
            for nb in neighbours(n, level, c) {
                if nb != c && !neighbours(n, level, nb).contains(&c) {
                    bad += 1;
                }
            }
        }
        // Diagonals around the cube's 8 corners are not mutual; everything else is.
        assert!(bad < 6 * 4 * 3, "{bad} one-way neighbour links");
    }

    #[test]
    fn flood_gives_every_cell_a_way_to_the_sea_and_receivers_come_first() {
        let (n, level) = (16usize, 4u8);
        // A bowl in the land: a ring of high ground around a basin, sea on one side.
        let h: Vec<f32> = (0..6 * n * n)
            .map(|c| {
                let r = c % (n * n);
                let (x, y) = ((r % n) as f32, (r / n) as f32);
                if c < n * n && x < 3.0 { -5.0 } else { 100.0 + 30.0 * ((x - 8.0).abs() + (y - 8.0).abs()).min(6.0) - 20.0 * (6.0 - ((x - 8.0).abs() + (y - 8.0).abs()).min(6.0)) }
            })
            .collect();
        let flow = priority_flood(&h, n, level);
        assert_eq!(flow.order.len(), h.len());
        let mut pos = vec![0usize; h.len()];
        for (i, c) in flow.order.iter().enumerate() {
            pos[*c as usize] = i;
        }
        for c in 0..h.len() {
            if h[c] > 0.0 {
                let r = flow.receiver[c];
                assert!(r != u32::MAX, "land cell without a receiver");
                assert!(pos[r as usize] < pos[c], "receiver must come first");
            }
        }
    }
}
