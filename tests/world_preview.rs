//! Look at the generated world through the terrain function. Run with:
//! `cargo test --release --test world_preview -- --ignored --nocapture`
use glam::DVec3;
use global_map_maker::planet::PlanetSettings;
use global_map_maker::terrain::Terrain;
use global_map_maker::worldgen::{WorldGrid, WORLD_LEVEL};
use std::sync::Arc;

fn env(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

#[test]
#[ignore]
fn world_preview() {
    let s = PlanetSettings::default();
    let g = WorldGrid::load_or_make(std::path::Path::new("cache/world"), &s, WORLD_LEVEL, None);
    let g = Arc::new(g);
    let t = Terrain::with_settings(&s).with_world(g.clone());
    let gridonly = std::env::var("GRID").is_ok();
    let (lat, lon, span, mf) = (env("LAT", 60.0).to_radians(), env("LON", 40.0).to_radians(), env("SPAN", 1.0), env("MAXF", 400.0));
    let n = 700usize;
    let c = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
    let e1 = c.cross(DVec3::Z).normalize();
    let e2 = c.cross(e1);
    let hs = |x: f64, y: f64| {
        let p = (c + e1 * x * span + e2 * y * span).normalize();
        if gridonly { g.height_smooth(p) } else { t.height_fn(p, mf) }
    };
    let mut out = format!("P6\n{n} {n}\n255\n").into_bytes();
    for j in 0..n {
        for i in 0..n {
            let (x, y) = ((i as f64 / n as f64) * 2.0 - 1.0, 1.0 - (j as f64 / n as f64) * 2.0);
            if x * x + y * y > 1.0 && span >= 1.0 {
                out.extend_from_slice(&[20, 20, 40]);
                continue;
            }
            let h = hs(x, y);
            let eps = 0.004 * span;
            let m = eps * span.min(1.0) * 6.371e6;
            let gx = (hs(x + eps, y) - hs(x - eps, y)) / (2.0 * m);
            let gy = (hs(x, y + eps) - hs(x, y - eps)) / (2.0 * m);
            let l = (0.75 + (gx - gy) * 4.0).clamp(0.25, 1.4);
            let col = if h <= 0.0 { [20.0, 60.0 + (h / 60.0).max(-40.0), 140.0] } else if h < 1500.0 { [70.0, 130.0, 60.0] } else if h < 3000.0 { [140.0, 120.0, 90.0] } else { [235.0, 235.0, 240.0] };
            out.extend_from_slice(&[(col[0] * l).min(255.0) as u8, (col[1] * l).min(255.0) as u8, (col[2] * l).min(255.0) as u8]);
        }
    }
    std::fs::write(std::env::var("OUT").unwrap_or("/tmp/wp.ppm".into()), out).unwrap();
}
