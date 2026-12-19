//! Relatório do catálogo HYG convertido: tempos de carga, contagens por magnitude e conferência
//! de estrelas conhecidas.
//!
//! `cargo run --release -p sv-catalog --example catalog_report [caminho do csv|csv.gz]`

use std::time::Instant;

use glam::DVec3;
use sv_catalog::{completeness_mag, default_cache_path, find_hyg_file, load_hyg, load_hyg_with_cache, Catalog};
use sv_core::frame::{radec_to_world, SUN_POS};
use sv_core::StarKind;

fn main() -> anyhow::Result<()> {
    let path = match std::env::args_os().nth(1) {
        Some(p) => p.into(),
        None => find_hyg_file().ok_or_else(|| anyhow::anyhow!("data/hyg/hygdata_v41.csv[.gz] não encontrado"))?,
    };
    println!("arquivo: {}", path.display());

    // --- tempos de carga ---
    let t = Instant::now();
    let cat = load_hyg_with_cache(&path, None)?;
    println!("carga sem cache (descompressão + conversão): {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    load_hyg(&path)?; // grava o cache se preciso
    let first = t.elapsed().as_secs_f64() * 1e3;
    let mut best = f64::INFINITY;
    for _ in 0..10 {
        let t = Instant::now();
        let c = load_hyg(&path)?;
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(c.len(), cat.len());
    }
    let cache = default_cache_path(&path);
    let size = std::fs::metadata(&cache).map(|m| m.len()).unwrap_or(0);
    println!("carga via load_hyg: 1ª chamada {first:.1} ms; com cache (melhor de 10) {best:.2} ms");
    println!("cache: {} ({:.2} MiB)", cache.display(), size as f64 / (1024.0 * 1024.0));

    // --- totais ---
    println!("\ntotal de estrelas: {}", cat.len());
    let mut by_kind = [0usize; 6];
    for s in &cat.stars {
        by_kind[s.kind as usize] += 1;
    }
    println!(
        "por tipo: SP {}  subgigantes {}  gigantes {}  supergigantes {}  anãs brancas {}  anãs marrons {}",
        by_kind[0], by_kind[1], by_kind[2], by_kind[3], by_kind[4], by_kind[5]
    );
    let n = |f: &dyn Fn(&sv_catalog::StarNames) -> bool| cat.names.iter().filter(|m| f(m)).count();
    println!(
        "com nome próprio {}  Bayer/Flamsteed {}  HIP {}  HD {}  HR {}  Gliese {}  tipo espectral {}  constelação {}",
        n(&|m| !m.proper.is_empty()),
        n(&|m| !m.bf.is_empty()),
        n(&|m| m.hip.is_some()),
        n(&|m| m.hd.is_some()),
        n(&|m| m.hr.is_some()),
        n(&|m| !m.gliese.is_empty()),
        n(&|m| !m.spect.is_empty()),
        n(&|m| !m.con.is_empty()),
    );

    // --- contagens por magnitude aparente vista do Sol ---
    let mags: Vec<f64> = (1..cat.len()).map(|i| cat.apparent_mag_from_sun(i)).collect();
    // (a V recalculada difere da do catálogo em ≲ 0.0005 mag — arredondamento de absmag —, o que
    // tira do corte parte das estrelas que estão exatamente no limite; daí as duas colunas)
    println!("\nestrelas até a magnitude aparente V vista do Sol (completeza adotada: {}):", completeness_mag());
    println!("  {:>9}  {:>11}  {:>11}", "limite", "recalculada", "do catálogo");
    let mut prev = 0usize;
    for lim in [6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0] {
        let c = mags.iter().filter(|&&m| m <= lim).count();
        let orig = cat.names[1..].iter().filter(|n| n.mag as f64 <= lim).count();
        let ratio = if prev > 0 { format!("  (x{:.2} sobre o anterior)", c as f64 / prev as f64) } else { String::new() };
        println!("  V <= {lim:>4.1}  {c:>11}  {orig:>11}{ratio}");
        prev = c;
    }
    let worst = (1..cat.len())
        .map(|i| (mags[i - 1] - cat.names[i].mag as f64).abs())
        .fold(0.0f64, f64::max);
    println!("  maior |V recalculada - V do catálogo|: {worst:.4} mag");

    // --- estrelas conhecidas ---
    println!("\n{:<18} {:>9} {:>7} {:>7} {:>9} {:>11} {:<13} espectro", "estrela", "dist pc", "V", "Teff K", "R/Rsol", "L_V/Lsol", "tipo");
    for q in [
        "Sol",
        "Sirius",
        "Vega",
        "Betelgeuse",
        "Rigil Kentaurus",
        "Toliman",
        "Proxima Centauri",
        "Barnard's Star",
        "Van Maanen's Star",
        "Arcturus",
        "Rigel",
        "Procyon",
        "Antares",
        "Polaris",
        "Canopus",
        "Aldebaran",
        "Deneb",
        "Gl 244B",
    ] {
        match cat.find(q) {
            Some(i) => print_star(&cat, i),
            None => println!("{q:<18} (não encontrada)"),
        }
    }
    if let (Some(a), Some(b)) = (cat.find("Rigil Kentaurus"), cat.find("Toliman")) {
        let sep = (cat.stars[a].pos - cat.stars[b].pos).length();
        println!("separação Alpha Cen A–B: {:.1} AU", sep / sv_core::frame::AU_PC);
    }

    // --- direções ---
    println!("\ndireções (unitárias, relativas ao Sol):");
    let dir = |ra_deg: f64, dec_deg: f64| radec_to_world(ra_deg.to_radians(), dec_deg.to_radians(), 1.0) - SUN_POS;
    let show = |name: &str, d: DVec3| {
        let l = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
        let b = d.z.asin().to_degrees();
        println!("  {name:<28} ({:+.5}, {:+.5}, {:+.5})  l = {l:8.4}°  b = {b:+8.4}°", d.x, d.y, d.z);
    };
    show("Sgr A* (esperado +X)", dir(266.41683, -29.00781));
    show("polo norte galáctico (+Z)", dir(192.85948, 27.12825));
    show("polo norte celeste", dir(0.0, 90.0));
    if let Some(i) = cat.find("Polaris") {
        show("Polaris", (cat.stars[i].pos - SUN_POS).normalize());
    }
    if let Some(i) = cat.find("Deneb") {
        show("Deneb (l≈84.3 b≈+2.0)", (cat.stars[i].pos - SUN_POS).normalize());
    }
    if let Some(i) = cat.find("Sirius") {
        show("Sirius (l≈227.2 b≈-8.9)", (cat.stars[i].pos - SUN_POS).normalize());
    }
    Ok(())
}

fn print_star(cat: &Catalog, i: usize) {
    let (s, n) = cat.get(i).unwrap();
    let kind = match s.kind {
        StarKind::MainSequence => "seq. princ.",
        StarKind::Subgiant => "subgigante",
        StarKind::Giant => "gigante",
        StarKind::Supergiant => "supergigante",
        StarKind::WhiteDwarf => "anã branca",
        StarKind::BrownDwarf => "anã marrom",
    };
    println!(
        "{:<18} {:>9.4} {:>7.2} {:>7.0} {:>9.4} {:>11.4e} {:<13} {}",
        n.display_name(),
        cat.distance_from_sun(i),
        cat.apparent_mag_from_sun(i),
        s.teff,
        s.radius_rsun,
        s.lum_v,
        kind,
        n.spect
    );
}
