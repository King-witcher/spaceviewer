//! Diagnósticos do sv-galaxy: números de validação, tempos e imagens PNG.
//!
//! cargo run --release -p sv-galaxy --example diagnostics --target-dir target/agent-galaxy [-- seções]
//! Seções: model pops local counts perf hr maps (padrão: todas).

use std::path::PathBuf;
use std::time::Instant;

use glam::DVec3;
use rayon::prelude::*;
use sv_core::color::blackbody_rgb;
use sv_core::frame::SUN_POS;
use sv_core::octree::{band_bright_mag, band_faint_mag, NodeKey, ROOT_HALF};
use sv_core::photometry::apparent_mag;
use sv_core::{Star, StarKind};
use sv_galaxy::model::{self, N_POP, POP_NAMES};
use sv_galaxy::popsyn::{self, NL};
use sv_galaxy::{ChunkKey, Galaxy, N_BANDS};

fn out_dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("diagnostics");
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn save_png(name: &str, w: usize, h: usize, rgb: &[u8]) {
    let path = out_dir().join(name);
    let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(rgb).unwrap();
    println!("  salvo {}", path.display());
}

fn srgb(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let y = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (y * 255.0 + 0.5) as u8
}

/// Classe espectral aproximada: 0=O 1=B 2=A 3=F 4=G 5=K 6=M; anãs brancas = 7.
fn class_of(teff: f32, kind: StarKind) -> usize {
    if kind == StarKind::WhiteDwarf {
        return 7;
    }
    match teff {
        t if t >= 30000.0 => 0,
        t if t >= 10000.0 => 1,
        t if t >= 7300.0 => 2,
        t if t >= 6000.0 => 3,
        t if t >= 5300.0 => 4,
        t if t >= 3900.0 => 5,
        _ => 6,
    }
}
const CLASS_NAMES: [&str; 8] = ["O", "B", "A", "F", "G", "K", "M", "WD"];

fn ck(band: usize, node: NodeKey) -> ChunkKey {
    ChunkKey { band: band as u8, node }
}

/// Todas as estrelas das bandas 0..=`max_band` a menos de `radius` de `center`.
fn stars_in_sphere(g: &Galaxy, center: DVec3, radius: f64, max_band: usize) -> Vec<Star> {
    let level = ((2.0 * ROOT_HALF / radius).log2().ceil() as u8).min(20);
    let n = 1u64 << level;
    let s = 2.0 * ROOT_HALF / n as f64;
    let idx = |v: f64| (((v + ROOT_HALF) / s).floor().max(0.0) as u64).min(n - 1) as u32;
    let lo = [idx(center.x - radius), idx(center.y - radius), idx(center.z - radius)];
    let hi = [idx(center.x + radius), idx(center.y + radius), idx(center.z + radius)];
    let mut keys = Vec::new();
    for band in 0..=max_band {
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    let node = NodeKey { level, x, y, z };
                    if node.distance_to(center) < radius {
                        keys.push(ck(band, node));
                    }
                }
            }
        }
    }
    keys.par_iter().flat_map_iter(|k| g.generate_chunk(*k).into_iter().filter(|s| s.pos.distance(center) < radius)).collect()
}

fn section_model(g: &Galaxy) {
    println!("\n== MODELO ==");
    let m = model::model();
    println!("normalizações: n_disk = {:?}\n  n_bulge = {:.5}  n_halo = {:.6e}  dust_a0 = {:.6e}", m.n_disk, m.n_bulge, m.n_halo, m.dust_a0);
    let d = g.density(SUN_POS);
    let tot: f64 = d.iter().sum();
    println!("densidade no Sol: total = {tot:.5} /pc³");
    for p in 0..N_POP {
        println!("  {:<11} {:.6}  ({:5.2}%)", POP_NAMES[p], d[p], 100.0 * d[p] / tot);
    }
    let integ = g.total_stars();
    let mut nstars = 0.0;
    let mut mass = 0.0;
    println!("totais no cubo raiz:");
    for p in 0..N_POP {
        let mm = g.population(p).mean_mass;
        println!("  {:<11} N = {:.3e}  massa média {:.3} M☉  massa = {:.3e} M☉  L_V médio/estrela = {:.4}", POP_NAMES[p], integ[p], mm, integ[p] * mm, g.population(p).mean_lum_v);
        nstars += integ[p];
        mass += integ[p] * mm;
    }
    println!("  TOTAL       N = {nstars:.3e}  massa estelar = {mass:.3e} M☉");
    let lum: f64 = (0..N_POP).map(|p| integ[p] * g.population(p).mean_lum_v).sum();
    println!("  luminosidade V total = {:.3e} L☉V  (M_V = {:.2})", lum, 4.83 - 2.5 * lum.log10());
    // densidade de superfície no Sol por população (estrelas/pc² em coluna) e fator dos braços
    let s = m.disk_surface(SUN_POS.x, SUN_POS.y);
    println!(
        "  Σ no Sol (estrelas/pc², coluna 2h·S): jovem {:.4} interm {:.3} velha {:.3} espessa {:.3} | S/n_disk: {:.3} {:.3} {:.3}",
        2.0 * s[0] * model::DISK_HZ[0], 2.0 * s[1] * model::DISK_HZ[1], 2.0 * s[2] * model::DISK_HZ[2], 2.0 * s[3] * model::DISK_HZ[3],
        s[0] / m.n_disk[0], s[1] / m.n_disk[1], s[2] / m.n_disk[2]
    );
    // braços: máximos locais do perfil jovem ao longo de raios de azimute β (Reid: 0 = Sol)
    for beta in [0.0f64, 45.0, 90.0, 180.0, 270.0] {
        let phi = std::f64::consts::PI - beta.to_radians();
        let prof: Vec<(f64, f64)> = (0..=400).map(|i| {
            let r = 2000.0 + i as f64 * 40.0;
            (r, m.spiral(r * phi.cos(), r * phi.sin(), r)[0])
        }).collect();
        let peaks: Vec<String> = (1..prof.len() - 1)
            .filter(|&i| prof[i].1 > prof[i - 1].1 && prof[i].1 >= prof[i + 1].1 && prof[i].1 > 0.05)
            .map(|i| format!("{:.2}({:.2})", prof[i].0 / 1000.0, prof[i].1))
            .collect();
        println!("  braços (jovens) em β = {beta:>3}°: picos R kpc (S) {}", peaks.join(" "));
    }
    // contraste dos braços: fator de densidade de superfície relativo à média do anel, em R
    for r in [4000.0, 6000.0, 8178.0, 10000.0, 12000.0] {
        let n = 2048;
        let v: Vec<[f64; 3]> = (0..n)
            .map(|j| {
                let phi = (j as f64 + 0.5) / n as f64 * std::f64::consts::TAU;
                let s = m.disk_surface(r * phi.cos(), r * phi.sin());
                [s[0], s[1], s[2]]
            })
            .collect();
        let txt: Vec<String> = (0..3)
            .map(|p| {
                let mean = v.iter().map(|s| s[p]).sum::<f64>() / n as f64;
                let mut f: Vec<f64> = v.iter().map(|s| s[p] / mean).collect();
                f.sort_by(|a, b| a.total_cmp(b));
                format!("{} p10 {:.2} p50 {:.2} p90 {:.2} máx {:.2}", ["jovem", "interm", "velha"][p], f[n / 10], f[n / 2], f[n * 9 / 10], f[n - 1])
            })
            .collect();
        println!("  contraste em R = {:.1} kpc (Σ/média do anel): {}", r / 1000.0, txt.join(" | "));
    }
    if std::env::var("SV_DEBUG_BAADE").is_ok() {
        for i in 0..=24 {
            let d = i as f64 * 100.0;
            let p = SUN_POS + gal_dir(1.0, -3.9) * d;
            let (a, h) = m.dust_plane(p.x, p.y);
            let nf = (model::DUST_NOISE_S * model::dust_noise(p)).exp() / model::DUST_NOISE_NORM;
            let r = (p.x * p.x + p.y * p.y).sqrt();
            println!("    baade d {d:>5.0} R {:.2} z {:>6.1} plano {:.2e} h {:.0} suave {:.2e} ruído {:.2} S_d {:.3} S̄ {:.3}", r / 1000.0, p.z, a, h, m.dust_smooth(p), nf, m.spiral(p.x, p.y, r)[3], m.arm_mean_at(r)[3]);
        }
    }
    // poeira
    let p0 = DVec3::new(SUN_POS.x, SUN_POS.y, 0.0);
    println!("poeira: A_V/kpc no plano junto ao Sol (suave) = {:.3}", 1000.0 * m.dust_smooth(p0));
    let gc = sv_galaxy::extinction_av(SUN_POS, DVec3::ZERO);
    let anti = sv_galaxy::extinction_av(SUN_POS, SUN_POS + DVec3::new(-3000.0, 0.0, 0.0));
    let pole = sv_galaxy::extinction_av(SUN_POS, SUN_POS + DVec3::new(0.0, 0.0, 3000.0));
    let l90 = sv_galaxy::extinction_av(SUN_POS, SUN_POS + DVec3::new(0.0, 1000.0, 0.0));
    println!("  A_V Sol→centro = {gc:.1}  Sol→anticentro 3 kpc = {anti:.2}  Sol→polo = {pole:.3}  l=90° 1 kpc = {l90:.2}");
    // média do fator de ruído
    let mut rng = sv_galaxy::rng::Rng::new(99);
    let (mut s1, mut s2, n) = (0.0, 0.0, 400_000);
    for _ in 0..n {
        let p = DVec3::new(rng.f64() * 30000.0 - 15000.0, rng.f64() * 30000.0 - 15000.0, rng.f64() * 600.0 - 300.0);
        let v = model::dust_noise(p);
        s1 += (model::DUST_NOISE_S * v).exp();
        s2 += v * v;
    }
    println!("  ruído: <exp(S·n)> = {:.4} (DUST_NOISE_NORM = {})  rms(n) = {:.3}", s1 / n as f64, model::DUST_NOISE_NORM, (s2 / n as f64).sqrt());
    let t = Instant::now();
    let mut acc = 0.0;
    for i in 0..200 {
        acc += sv_galaxy::extinction_av(SUN_POS, DVec3::new(i as f64 * 40.0, 3000.0, 100.0));
    }
    println!("  extinction_av: {:.1} µs por raio de ~9 kpc (soma {acc:.1})", t.elapsed().as_secs_f64() * 1e6 / 200.0);
    dust_targets();
    // nuvens: A_V só da nuvem através do centro, sem e com o ruído (mediana de 24 visadas a
    // 0.5 σ_curto do centro e a visada central)
    println!("  nuvens: A_V da nuvem pelo centro — suave | com ruído (centro, mediana do anel 0.5σ)");
    for (i, c) in model::DUST_CLOUDS.iter().enumerate() {
        let cw = &m.clouds[i];
        let col = |dir: DVec3, noise: bool| {
            let (a, b, k) = (c.d - 5.0 * c.sigma_depth, c.d + 5.0 * c.sigma_depth, 400);
            let h = (b - a) / k as f64;
            (0..k)
                .map(|j| {
                    let p = SUN_POS + dir * (a + (j as f64 + 0.5) * h);
                    let f = if noise { (model::DUST_NOISE_S * model::dust_noise(p)).exp() / model::DUST_NOISE_NORM } else { 1.0 };
                    m.dust_clouds(p) * f * h
                })
                .sum::<f64>()
        };
        let short = cw.view.cross(cw.axis).normalize();
        let mut ring: Vec<f64> = (0..24)
            .map(|j| {
                let a = j as f64 / 24.0 * std::f64::consts::TAU;
                let off = (cw.axis * a.cos() * c.sigma_long + short * a.sin() * c.sigma_short) * 0.5;
                col((cw.center + off - SUN_POS).normalize(), true)
            })
            .collect();
        ring.sort_by(|a, b| a.total_cmp(b));
        println!("    {:<20} {:.2} | {:.2} ({:.2})", c.name, col(cw.view, false), col(cw.view, true), ring[12]);
    }
}

/// Direção de coordenadas galácticas (graus) vistas do Sol: +X = l 0°, +Y = l 90°, +Z = polo norte.
fn gal_dir(l_deg: f64, b_deg: f64) -> DVec3 {
    let (l, b) = (l_deg.to_radians(), b_deg.to_radians());
    DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin())
}

/// Extinção do modelo × valores observados (ver as referências junto às constantes DUST_* de
/// model.rs). Para cada alvo: a linha de visada exata e a mediana/faixa de 24 linhas de visada
/// num anel de 0.5° em volta (o ruído da poeira varia de uma linha para outra, como no céu real).
fn dust_targets() {
    println!("  A_V do modelo × observado:");
    let av = |l: f64, b: f64, d: f64| sv_galaxy::extinction_av(SUN_POS, SUN_POS + gal_dir(l, b) * d);
    let ring = |l: f64, b: f64, d: f64, r: f64| {
        let mut v: Vec<f64> = (0..24).map(|i| {
            let a = i as f64 / 24.0 * std::f64::consts::TAU;
            av(l + r * a.cos() / b.to_radians().cos().max(0.05), b + r * a.sin(), d)
        }).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        (v[12], v[2], v[21])
    };
    println!("    {:<44} {:>7} {:>22} {:>12}", "direção", "exata", "anel 0.5°: med [p10,p90]", "observado");
    for (label, l, b, d, obs) in [
        ("polo norte b=90°, coluna inteira", 0.0, 90.0, 30000.0, "0.05–0.1"),
        ("polo sul b=−90°, coluna inteira", 0.0, -90.0, 30000.0, "0.05–0.1"),
        ("janela de Baade (1.0°, −3.9°), 8 kpc", 1.0, -3.9, 8000.0, "1.4–2.0"),
        ("Sgr I (1.4°, −2.6°), 8 kpc", 1.4, -2.6, 8000.0, "~1.5–2.5 (?)"),
        ("centro galáctico (Sgr A*, b −0.146°), 8.18 kpc", 0.0, -0.1457, 8178.0, "25–35"),
        ("anticentro (180°, 0°), até a borda", 180.0, 0.0, 30000.0, "alg. mag"),
        ("Cisne (80°, 0°), 2 kpc", 80.0, 0.0, 2000.0, "—"),
        ("Ofiúco (0°, +15°), coluna inteira", 0.0, 15.0, 30000.0, "—"),
    ] {
        let (med, lo, hi) = ring(l, b, d, 0.5);
        println!("    {label:<44} {:>7.2} {:>8.2} [{:.2}, {:.2}] {:>12}", av(l, b, d), med, lo, hi, obs);
    }
    // de onde vem a extinção: A_V acumulada por distância
    for (label, l, b) in [("Baade", 1.0, -3.9), ("Sgr I", 1.4, -2.6), ("centro", 0.0, -0.1457)] {
        let cum: Vec<String> = [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0, 7800.0, 8178.0].iter().map(|&d| format!("{:.0}:{:.2}", d / 100.0, av(l, b, d))).collect();
        println!("    acumulada (hm:A_V) {label:<7} {}", cum.join("  "));
    }
    // média em longitude
    for (label, b, d, obs) in [("|b| = 30°, coluna inteira, média em l (N e S)", 30.0, 30000.0, "0.1–0.2"), ("|b| = 10°, coluna inteira, média em l (N e S)", 10.0, 30000.0, "~0.3–0.6 (?)")] {
        let m: f64 = (0..72).map(|i| 0.5 * (av(i as f64 * 5.0, b, d) + av(i as f64 * 5.0, -b, d))).sum::<f64>() / 72.0;
        println!("    {label:<44} {m:>7.2} {:>22} {obs:>12}", "");
    }
    for d in [1000.0, 2000.0, 3000.0] {
        let mut v: Vec<f64> = (0..72).map(|i| av(i as f64 * 5.0, 0.0, d) / (d / 1000.0)).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        println!("    plano b=0, {:.0} kpc: A_V/kpc mediana em l {:.2} [p10 {:.2}, p90 {:.2}]   (observado 0.7–1.0 mag/kpc)", d / 1000.0, v[36], v[7], v[64]);
    }
}

fn section_pops(g: &Galaxy) {
    println!("\n== POPULAÇÕES ==");
    println!("sequência principal (massa → Teff, M_V) [solar, meia-idade]:");
    let def = &popsyn::POP_DEFS[2];
    for &m in &[0.08, 0.1, 0.12, 0.16, 0.23, 0.37, 0.5, 0.57, 0.68, 0.87, 1.0, 1.33, 1.61, 2.3, 3.38, 5.4, 11.8, 20.2, 43.0, 120.0] {
        let tr = popsyn::Track::new(m, def);
        let tau = (5.0 / tr.t_ms).min(0.45);
        let s = tr.ms(tau);
        println!("  m = {:6.2}  Teff = {:6.0} K  M_V = {:6.2}  t_MS = {:9.4} Gyr", m, 10f64.powf(s.logt), s.mv, tr.t_ms);
    }
    println!("frações por banda (em % das estrelas da população) e nº de modelos:");
    print!("  nível  M_V        ");
    for p in 0..N_POP {
        print!("{:>18}", POP_NAMES[p]);
    }
    println!();
    for l in 0..NL {
        print!("  {:2}  [{:5.1},{:5.1})", l, band_bright_mag(l as u8), band_faint_mag(l as u8));
        for p in 0..N_POP {
            let t = g.population(p);
            print!("  {:9.5} ({:5})", 100.0 * t.frac[l], t.bands[l].attr.len());
        }
        println!();
    }
    for p in 0..N_POP {
        let t = g.population(p);
        println!("  {:<11} viva = {:.4}  <m> = {:.3}  <L_V> = {:.4}  L_V(M_V>6.5)/estrela = {:.5}", POP_NAMES[p], t.alive_frac, t.mean_mass, t.mean_lum_v, t.mean_lum_fainter_than(6.5));
    }
}

/// Mistura local (pesos = densidade de cada população no Sol): frações por classe e função de
/// luminosidade, direto das tabelas (sem ruído de Poisson).
fn section_local(g: &Galaxy) {
    println!("\n== VIZINHANÇA SOLAR ==");
    let d = g.density(SUN_POS);
    let tot: f64 = d.iter().sum();
    let mut cls = [0.0f64; 8];
    let mut giants = 0.0;
    let mut lf = vec![0.0f64; 32]; // M_V de -6 a 26, 1 mag
    for p in 0..N_POP {
        let t = g.population(p);
        for l in 0..NL {
            let b = &t.bands[l];
            for j in 0..b.attr.len() {
                let w = d[p] * t.frac[l] / b.attr.len() as f64;
                if matches!(b.attr[j].kind, StarKind::Giant | StarKind::Supergiant) {
                    giants += w;
                } else {
                    cls[class_of(b.attr[j].teff, b.attr[j].kind)] += w;
                }
                let mv = 4.83 - 2.5 * (b.attr_lum[j] as f64).log10();
                let i = (mv + 6.0).floor();
                if i >= 0.0 && (i as usize) < lf.len() {
                    lf[i as usize] += w;
                }
            }
        }
    }
    println!("densidade local (modelo) = {tot:.5} estrelas/pc³");
    println!("frações esperadas (anãs+subgigantes por Teff; RECONS: M~75 K~12 G~7 F~3 A~0.6 WD~5-6 %):");
    for c in 0..8 {
        println!("  {:<3} {:7.3}%   ({:.5} /pc³)", CLASS_NAMES[c], 100.0 * cls[c] / tot, cls[c]);
    }
    println!("  gigantes {:7.3}%   ({:.2e} /pc³)", 100.0 * giants / tot, giants);
    println!("função de luminosidade local Φ(M_V) [estrelas/pc³/mag]:");
    for (i, v) in lf.iter().enumerate() {
        let mv = i as f64 - 6.0;
        if *v > 0.0 {
            println!("  M_V {:5.1}..{:5.1}  {:.3e}  {}", mv, mv + 1.0, v, "#".repeat((v * 4000.0).round() as usize));
        }
    }
    // realização: esfera de 20 pc
    let t = Instant::now();
    let stars = stars_in_sphere(g, SUN_POS, 20.0, N_BANDS - 1);
    let vol = 4.0 / 3.0 * std::f64::consts::PI * 20f64.powi(3);
    println!("esfera de 20 pc gerada: {} estrelas → {:.4} /pc³  ({:.2} s)", stars.len(), stars.len() as f64 / vol, t.elapsed().as_secs_f64());
    let mut c = [0usize; 9];
    for s in &stars {
        if matches!(s.kind, StarKind::Giant | StarKind::Supergiant) {
            c[8] += 1;
        } else {
            c[class_of(s.teff, s.kind)] += 1;
        }
    }
    for i in 0..8 {
        println!("  {:<3} {:5}  {:6.2}%", CLASS_NAMES[i], c[i], 100.0 * c[i] as f64 / stars.len() as f64);
    }
    println!("  gig {:5}  {:6.2}%", c[8], 100.0 * c[8] as f64 / stars.len() as f64);
}

fn section_counts(g: &Galaxy) {
    println!("\n== CONTAGENS DE ESTRELAS BRILHANTES VISTAS DO SOL (procedural puro, sem catálogo) ==");
    let real = [(6.0, 5000.0), (6.5, 9000.0), (7.0, 15000.0), (8.0, 41000.0), (9.0, 120000.0)];
    let t = Instant::now();
    let sel = g.select_chunks(SUN_POS, 9.0, f64::INFINITY, 3.0);
    // (V sem extinção, V com extinção, Teff, tipo)
    let stars: Vec<(f32, f32, f32, StarKind)> = sel
        .chunks
        .par_iter()
        .flat_map_iter(|k| {
            g.generate_chunk(*k).into_iter().filter_map(|s| {
                let m = apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS));
                (m < 9.0).then(|| (m as f32, (m + sv_galaxy::extinction_av(SUN_POS, s.pos)) as f32, s.teff, s.kind))
            })
        })
        .collect();
    println!("seleção m_lim = 9: {} chunks, {:.0} estrelas; {} com V < 9 ({:.2} s)", sel.chunks.len(), sel.expected_stars, stars.len(), t.elapsed().as_secs_f64());
    println!("  limite   real    | sem extinção  razão | com extinção  razão");
    for (v, r) in real {
        let n = stars.iter().filter(|s| (s.0 as f64) < v).count();
        let ne = stars.iter().filter(|s| (s.1 as f64) < v).count();
        println!("  V < {v:3.1}  {r:7.0} | {n:7}       {:.2}  | {ne:7}       {:.2}", n as f64 / r, ne as f64 / r);
    }
    for (vlim, note) in [(6.0f32, "real aprox. (BSC): O 1% B 19% A 22% F 13% G 13% K 25% M 6%"), (9.0, "real aprox. (HD/Tycho): B 8% A 20% F 20% G 15% K 31% M 4%")] {
        println!("composição V < {vlim} por Teff, sem extinção / com extinção  [{note}]:");
        let mut c = [[0usize; 8]; 2];
        let mut giants = [0usize; 2];
        let mut tot = [0usize; 2];
        for s in &stars {
            for (e, m) in [s.0, s.1].into_iter().enumerate() {
                if m < vlim {
                    c[e][class_of(s.2, s.3)] += 1;
                    tot[e] += 1;
                    if matches!(s.3, StarKind::Giant | StarKind::Supergiant) {
                        giants[e] += 1;
                    }
                }
            }
        }
        for i in 0..7 {
            println!("  {:<3} {:6} {:5.1}%  | {:6} {:5.1}%", CLASS_NAMES[i], c[0][i], 100.0 * c[0][i] as f64 / tot[0].max(1) as f64, c[1][i], 100.0 * c[1][i] as f64 / tot[1].max(1) as f64);
        }
        println!("  gigantes/supergigantes: {:.1}% | {:.1}%", 100.0 * giants[0] as f64 / tot[0].max(1) as f64, 100.0 * giants[1] as f64 / tot[1].max(1) as f64);
    }
    let cnt = |v: f32| stars.iter().filter(|s| s.0 < v).count();
    let brightest = stars.iter().map(|s| s.0).fold(f32::INFINITY, f32::min);
    println!("  estrela mais brilhante: V = {:.2};  V<1: {}  V<2: {}  V<3: {}  V<4: {}  V<5: {}", brightest, cnt(1.0), cnt(2.0), cnt(3.0), cnt(4.0), cnt(5.0));
    println!("  (real: V<1: 15, V<2: 48, V<3: 171, V<4: 513, V<5: 1602)");
}

const BULGE_CAM: DVec3 = DVec3::new(300.0, -200.0, 150.0);

fn section_perf(g: &Galaxy) {
    println!("\n== DESEMPENHO ==");
    println!("generate_chunk (1 thread): chunks de tamanhos variados (nível escolhido pela contagem esperada)");
    println!("  região banda nível      λ   estrelas/chunk   M estrelas/s   µs/chunk");
    for (name, p) in [("Sol ", SUN_POS), ("bojo", DVec3::splat(100.0))] {
        for band in [5usize, 9, 13] {
            for target in [10.0f64, 100.0, 1000.0, 1.0e4, 1.0e5, 1.0e6] {
                let level = (0..=20u8)
                    .min_by(|a, b| {
                        let e = |l: u8| (g.expected_chunk_count(ck(band, NodeKey::containing(p, l).unwrap())).max(1e-9) / target).ln().abs();
                        e(*a).total_cmp(&e(*b))
                    })
                    .unwrap();
                let base = NodeKey::containing(p, level).unwrap();
                let lam = g.expected_chunk_count(ck(band, base));
                if lam < target / 3.0 || lam > target * 3.0 {
                    continue;
                }
                // bloco compacto de chunks vizinhos distintos, para não medir sempre o mesmo
                let side = (((3.0e6 / lam).cbrt().ceil() as u32).clamp(1, 16)).min(1u32 << level);
                let reps = side * side * side;
                let o = |v: u32| v.saturating_sub(side / 2).min((1u32 << level) - side);
                let (x0, y0, z0) = (o(base.x), o(base.y), o(base.z));
                let t = Instant::now();
                let mut n = 0usize;
                for i in 0..reps {
                    n += std::hint::black_box(g.generate_chunk(ck(band, NodeKey { level, x: x0 + i % side, y: y0 + i / side % side, z: z0 + i / (side * side) }))).len();
                }
                let dt = t.elapsed().as_secs_f64();
                println!("  {name}   {band:2}    {level:2}  {lam:9.1}  {:10}      {:8.2}     {:9.1}", n / reps as usize, n as f64 / dt / 1e6, dt / reps as f64 * 1e6);
            }
        }
    }
    println!("caminhada raiz→chunk (chunk_count, 1 thread):");
    for (band, level) in [(9usize, 12u8), (13, 14), (16, 16), (18, 22)] {
        let base = NodeKey::containing(SUN_POS, level).unwrap();
        let reps = 200_000u32;
        // vizinhos (cache de repartições quente)
        let t = Instant::now();
        let mut n = 0u64;
        for i in 0..reps {
            n += g.chunk_count(ck(band, NodeKey { level, x: base.x + (i % 64), y: base.y + (i / 64 % 64), z: base.z + i / 4096 }));
        }
        let warm = t.elapsed().as_secs_f64() * 1e9 / reps as f64;
        // espalhados pelo disco (cache frio)
        let t = Instant::now();
        let mut m = 0u64;
        let reps2 = 20_000u32;
        let stride = (1u32 << level) / 256;
        for i in 0..reps2 {
            m += g.chunk_count(ck(band, NodeKey { level, x: stride * (64 + i % 128), y: stride * (64 + i / 128 % 128), z: base.z + i / 16384 }));
        }
        let cold = t.elapsed().as_secs_f64() * 1e9 / reps2 as f64;
        println!("  banda {band:2} nível {level:2}: {warm:6.0} ns/chunk vizinhos ({n} estrelas em {reps}), {cold:6.0} ns/chunk espalhados ({m} em {reps2})");
    }
    for (m_lim, name, cam) in [(10.0, "Sol", SUN_POS), (6.5, "bojo", BULGE_CAM)] {
        let sel = g.select_chunks(cam, m_lim, f64::INFINITY, 3.0);
        let t = Instant::now();
        let mut n = 0u64;
        for _ in 0..10 {
            n += sel.chunks.iter().map(|k| g.chunk_count(*k)).sum::<u64>();
        }
        println!("  chunk_count em toda a seleção m_lim={m_lim} ({name}): {:.0} ns/chunk ({} chunks, {} estrelas)", t.elapsed().as_secs_f64() * 1e9 / (10 * sel.chunks.len()) as f64, sel.chunks.len(), n / 10);
    }
    {
        let base = NodeKey::containing(SUN_POS, 12).unwrap();
        let t = Instant::now();
        let mut acc = 0.0;
        let reps = 2_000_000u32;
        for i in 0..reps {
            acc += g.expected_chunk_count(ck(12, NodeKey { level: 12, x: base.x + (i % 128), y: base.y + (i / 128 % 128), z: base.z + (i / 16384 % 8) }));
        }
        println!("expected_chunk_count: {:.0} ns/chamada (soma {acc:.0})", t.elapsed().as_secs_f64() * 1e9 / reps as f64);
    }
    println!("select_chunks (1 thread; 1ª chamada com cache frio / média de 20 seguintes):");
    println!("  câmera  cpr  m_lim   chunks   estrelas   visíveis(V<m_lim)    1ª ms   média ms   níveis das bandas");
    for cpr in [3.0, 2.0] {
        for (name, cam) in [("Sol ", SUN_POS), ("bojo", BULGE_CAM)] {
            for m_lim in [6.5, 10.0, 13.0, 16.0] {
                let t = Instant::now();
                let mut sel = g.select_chunks(cam, m_lim, f64::INFINITY, cpr);
                let first = t.elapsed().as_secs_f64() * 1e3;
                let reps = 20;
                let t = Instant::now();
                for _ in 0..reps {
                    sel = std::hint::black_box(g.select_chunks(cam, m_lim, f64::INFINITY, cpr));
                }
                let dt = t.elapsed().as_secs_f64() / reps as f64 * 1e3;
                let visible = if sel.expected_stars < 3.0e7 {
                    let v: usize = sel.chunks.par_iter().map(|k| g.generate_chunk(*k).iter().filter(|s| apparent_mag(s.abs_mag(), s.pos.distance(cam)) < m_lim).count()).sum();
                    format!("{v:10}")
                } else {
                    "         -".to_string()
                };
                let lv: Vec<String> = sel.band_levels.iter().map(|l| l.to_string()).collect();
                println!("  {name}   {cpr:3.1}  {m_lim:4.1}  {:7}  {:9.3e}  {visible}         {first:7.3}   {dt:7.3}   {}", sel.chunks.len(), sel.expected_stars, lv.join(","));
            }
            let t = Instant::now();
            let sel = g.select_chunks(cam, 16.0, 2.0e7, cpr);
            println!("  {name}   {cpr:3.1}  16.0 com max_stars 2e7: {} chunks, m_lim_eff = {:.3}, {:.3e} estrelas, {:.3} ms", sel.chunks.len(), sel.m_lim_eff, sel.expected_stars, t.elapsed().as_secs_f64() * 1e3);
        }
    }
    // throughput multi-thread
    for (name, cam, m_lim) in [("Sol", SUN_POS, 11.0), ("Sol", SUN_POS, 13.0), ("bojo", BULGE_CAM, 9.0)] {
        let sel = g.select_chunks(cam, m_lim, f64::INFINITY, 3.0);
        let t = Instant::now();
        let n: usize = sel.chunks.par_iter().map(|k| g.generate_chunk(*k).len()).sum();
        let dt = t.elapsed().as_secs_f64();
        println!("geração paralela da seleção m_lim={m_lim} ({name}): {} chunks, {} estrelas em {:.3} s ({:.1} M/s, {} threads)", sel.chunks.len(), n, dt, n as f64 / dt / 1e6, rayon::current_num_threads());
    }
    // Com catálogo: as próprias estrelas com V < 9 vistas do Sol viram um "catálogo" sintético.
    let sel = g.select_chunks(SUN_POS, 9.0, f64::INFINITY, 3.0);
    let mut cat: Vec<Star> = sel.chunks.par_iter().flat_map_iter(|k| g.generate_chunk(*k).into_iter().filter(|s| apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS)) < 9.0)).collect();
    for (i, s) in cat.iter_mut().enumerate() {
        s.catalog_index = i as u32;
    }
    let ncat = cat.len();
    let t = Instant::now();
    let gc = Galaxy::new(cat, 9.0);
    println!("com catálogo sintético de {} estrelas (m_complete = 9): Galaxy::new {:.1} ms", ncat, t.elapsed().as_secs_f64() * 1e3);
    for m_lim in [6.5, 10.0, 13.0, 16.0] {
        let reps = 20;
        let t = Instant::now();
        let mut sel = Default::default();
        for _ in 0..reps {
            sel = std::hint::black_box(gc.select_chunks(SUN_POS, m_lim, f64::INFINITY, 3.0));
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        println!("  câmera Sol  m_lim {m_lim:4.1}: {:7} chunks  {:.3e} estrelas  {:8.3} ms", sel.chunks.len(), sel.expected_stars, dt * 1e3);
    }
    let sel = gc.select_chunks(SUN_POS, 11.0, f64::INFINITY, 3.0);
    let t = Instant::now();
    let (n, nc): (usize, usize) = sel
        .chunks
        .par_iter()
        .map(|k| {
            let v = gc.generate_chunk(*k);
            (v.len(), v.iter().filter(|s| s.catalog_index != Star::PROCEDURAL).count())
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let dt = t.elapsed().as_secs_f64();
    println!("  geração paralela da seleção m_lim=11: {} chunks, {} estrelas ({} de catálogo) em {:.3} s ({:.1} M/s)", sel.chunks.len(), n, nc, dt, n as f64 / dt / 1e6);
}

struct HrImage {
    w: usize,
    h: usize,
    acc: Vec<f32>,
}

impl HrImage {
    const LOGT_MAX: f64 = 4.75;
    const LOGT_MIN: f64 = 3.30;
    const MV_MIN: f64 = -10.0;
    const MV_MAX: f64 = 20.0;
    fn new() -> HrImage {
        HrImage { w: 900, h: 1050, acc: vec![0.0; 900 * 1050] }
    }
    fn add(&mut self, s: &Star) {
        let x = (Self::LOGT_MAX - (s.teff as f64).log10()) / (Self::LOGT_MAX - Self::LOGT_MIN) * self.w as f64;
        let y = (s.abs_mag() - Self::MV_MIN) / (Self::MV_MAX - Self::MV_MIN) * self.h as f64;
        if x >= 0.0 && y >= 0.0 && (x as usize) < self.w && (y as usize) < self.h {
            self.acc[y as usize * self.w + x as usize] += 1.0;
        }
    }
    fn save(&self, name: &str) {
        let max = self.acc.iter().cloned().fold(0.0, f32::max).max(1.0);
        let mut rgb = vec![0u8; self.w * self.h * 3];
        for y in 0..self.h {
            for x in 0..self.w {
                let c = self.acc[y * self.w + x];
                let logt = Self::LOGT_MAX - (x as f64 + 0.5) / self.w as f64 * (Self::LOGT_MAX - Self::LOGT_MIN);
                let col = blackbody_rgb(10f64.powf(logt));
                let mx = col[0].max(col[1]).max(col[2]);
                let v = if c > 0.0 { 0.25 + 0.75 * (1.0 + c).ln() / (1.0 + max).ln() } else { 0.0 };
                let mv = Self::MV_MIN + (y as f64 + 0.5) / self.h as f64 * (Self::MV_MAX - Self::MV_MIN);
                let dy = (Self::MV_MAX - Self::MV_MIN) / self.h as f64;
                let grid = (mv / 5.0 - (mv / 5.0).round()).abs() * 5.0 < dy * 0.5;
                let gridx = [3900f64, 5300.0, 6000.0, 7300.0, 10000.0, 30000.0].iter().any(|t| (t.log10() - logt).abs() < 0.5 * (Self::LOGT_MAX - Self::LOGT_MIN) / self.w as f64);
                let bg = if grid || gridx { 0.012 } else { 0.0 };
                for ch in 0..3 {
                    rgb[(y * self.w + x) * 3 + ch] = srgb((col[ch] / mx * v * v).max(bg));
                }
            }
        }
        save_png(name, self.w, self.h, &rgb);
    }
}

fn section_hr(g: &Galaxy) {
    println!("\n== DIAGRAMAS HR ==");
    let t = Instant::now();
    let stars = stars_in_sphere(g, SUN_POS, 78.0, N_BANDS - 1);
    println!("amostra limitada por volume (78 pc): {} estrelas ({:.2} s)", stars.len(), t.elapsed().as_secs_f64());
    let mut img = HrImage::new();
    for s in &stars {
        img.add(s);
    }
    img.save("hr_volume.png");
    // volume maior só para as bandas luminosas (M_V < 8): 400 pc
    let stars = stars_in_sphere(g, SUN_POS, 400.0, 10);
    println!("amostra de 400 pc, M_V < 8: {} estrelas", stars.len());
    let mut img = HrImage::new();
    for s in &stars {
        img.add(s);
    }
    img.save("hr_volume_400pc_bright.png");
    let sel = g.select_chunks(SUN_POS, 8.0, f64::INFINITY, 3.0);
    let stars: Vec<Star> = sel.chunks.par_iter().flat_map_iter(|k| g.generate_chunk(*k).into_iter().filter(|s| apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS)) < 8.0)).collect();
    println!("amostra limitada por magnitude (V < 8): {} estrelas", stars.len());
    let mut img = HrImage::new();
    for s in &stars {
        img.add(s);
    }
    img.save("hr_maglim.png");
}

/// Acumula luz V (ponderada pela cor) numa imagem; `proj` devolve (x, y) em pixels.
fn render_map(g: &Galaxy, name: &str, w: usize, h: usize, max_band: usize, proj: impl Fn(DVec3) -> (f64, f64) + Sync, gain: f32, mark_sun: bool) {
    let t = Instant::now();
    let mut keys = Vec::new();
    // bandas 0..=max_band em chunks de 4 kpc (nível espacial 4)
    for band in 0..=max_band {
        let n = 16u32;
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    let k = ck(band, NodeKey { level: 4, x, y, z });
                    let lam = g.expected_chunk_count(k);
                    if lam > 1e-3 {
                        keys.push((k, lam));
                    }
                }
            }
        }
    }
    // cor por Teff pré-tabelada (log Teff de 3.3 a 4.8)
    let lut: Vec<[f32; 3]> = (0..1024).map(|i| blackbody_rgb(10f64.powf(3.3 + 1.5 * (i as f64 + 0.5) / 1024.0))).collect();
    // lotes de carga parecida: nós em ordem decrescente de λ distribuídos em rodízio
    keys.sort_by(|a, b| b.1.total_cmp(&a.1));
    let nb = (rayon::current_num_threads() * 2).max(1);
    let mut batches: Vec<Vec<ChunkKey>> = vec![Vec::new(); nb];
    for (i, (k, _)) in keys.iter().enumerate() {
        batches[i % nb].push(*k);
    }
    let (acc, count) = batches
        .par_iter()
        .map(|batch| {
            let mut acc = vec![0.0f32; w * h * 3];
            let mut count = 0usize;
            for k in batch {
                for s in g.generate_chunk(*k) {
                    let (x, y) = proj(s.pos);
                    if x >= 0.0 && y >= 0.0 && (x as usize) < w && (y as usize) < h {
                        let ti = (((s.teff.log10() - 3.3) / 1.5 * 1024.0) as isize).clamp(0, 1023) as usize;
                        let c = lut[ti];
                        let i = (y as usize * w + x as usize) * 3;
                        acc[i] += c[0] * s.lum_v;
                        acc[i + 1] += c[1] * s.lum_v;
                        acc[i + 2] += c[2] * s.lum_v;
                    }
                    count += 1;
                }
            }
            (acc, count)
        })
        .reduce(
            || (Vec::new(), 0usize),
            |(mut a, ca), (b, cb)| {
                if a.is_empty() {
                    return (b, ca + cb);
                }
                for (x, y) in a.iter_mut().zip(&b) {
                    *x += *y;
                }
                (a, ca + cb)
            },
        );
    let mut rgb = vec![0u8; w * h * 3];
    for i in 0..w * h {
        let px = [acc[i * 3] * gain, acc[i * 3 + 1] * gain, acc[i * 3 + 2] * gain];
        // compressão suave preservando matiz
        let m = px[0].max(px[1]).max(px[2]);
        let k = if m > 0.0 { (1.0 + m).ln() / (1.0 + 2000.0f32).ln() / m } else { 0.0 };
        for ch in 0..3 {
            rgb[i * 3 + ch] = srgb(px[ch] * k);
        }
    }
    if mark_sun {
        // cruz verde na posição do Sol
        let (sx, sy) = proj(SUN_POS);
        for d in -9i64..=9 {
            if d.abs() < 4 {
                continue;
            }
            for (x, y) in [(sx as i64 + d, sy as i64), (sx as i64, sy as i64 + d)] {
                if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                    let i = (y as usize * w + x as usize) * 3;
                    rgb[i..i + 3].copy_from_slice(&[40, 255, 40]);
                }
            }
        }
    }
    println!("{name}: {} chunks, {} estrelas, {:.2} s", keys.len(), count, t.elapsed().as_secs_f64());
    save_png(name, w, h, &rgb);
}

fn section_maps(g: &Galaxy) {
    println!("\n== MAPAS ==");
    let integ = g.total_stars();
    for l in 0..=7 {
        let n: f64 = (0..N_POP).map(|p| integ[p] * g.population(p).frac[l]).sum();
        println!("  nível {l}: {:.3e} estrelas na galáxia", n);
    }
    let r = 20000.0;
    let (w, h) = (1100usize, 1100usize);
    // vista do polo norte galáctico: Sol embaixo (cruz verde), l = 90° à esquerda (convenção usual)
    render_map(g, "topdown.png", w, h, 3, |p| ((r - p.y) / (2.0 * r) * w as f64, (r - p.x) / (2.0 * r) * h as f64), 2.0e-3, true);
    render_map(g, "topdown_all.png", w, h, 5, |p| ((r - p.y) / (2.0 * r) * w as f64, (r - p.x) / (2.0 * r) * h as f64), 4.0e-3, true);
    let (w, h) = (1400usize, 500usize);
    let zr = r * h as f64 / w as f64;
    // de perfil, vista de fora no plano galáctico, olhando ao longo do eixo X
    render_map(g, "edgeon.png", w, h, 5, |p| ((p.y + r) / (2.0 * r) * w as f64, (zr - p.z) / (2.0 * zr) * h as f64), 6.0e-4, false);
}

/// Imprime o bloco de constantes dos braços para `glsl/galaxy_model.glsl` (seção `glsl`, só quando
/// pedida explicitamente).
fn section_glsl() {
    use sv_galaxy::model::*;
    let m = model();
    let f = |v: f64| format!("{v:?}");
    let arr = |name: &str, get: &dyn Fn(&ArmW, usize) -> f64| {
        let vals: Vec<String> = (0..N_WIND).map(|k| f(get(&m.arms[WIND_ARM[k]], k))).collect();
        println!("const float {name}[GM_N_WIND] = float[GM_N_WIND]({});", vals.join(", "));
    };
    println!("const int GM_N_WIND = {N_WIND};");
    arr("GM_WIND_B_MIN", &|a, _| a.b_min);
    arr("GM_WIND_B_MAX", &|a, _| a.b_max);
    arr("GM_WIND_TAU_OUT", &|a, _| a.tau_out);
    arr("GM_WIND_TAU_IN", &|a, _| a.tau_in);
    arr("GM_WIND_B_K", &|a, _| a.b_k);
    arr("GM_WIND_LN_RK", &|a, _| a.ln_rk);
    arr("GM_WIND_T_LO", &|a, _| a.t_lo);
    arr("GM_WIND_T_HI", &|a, _| a.t_hi);
    arr("GM_WIND_B_LO2", &|a, _| a.b_lo2);
    arr("GM_WIND_DT_LO2", &|a, _| a.dt_lo2);
    arr("GM_WIND_B_LO3", &|a, _| a.b_lo3);
    arr("GM_WIND_DT_LO3", &|a, _| a.dt_lo3);
    arr("GM_WIND_B_HI2", &|a, _| a.b_hi2);
    arr("GM_WIND_DT_HI2", &|a, _| a.dt_hi2);
    arr("GM_WIND_PH", &|a, _| a.ph);
    arr("GM_WIND_OFS", &|_, k| WIND_OFS[k]);
    let w: Vec<String> = (0..N_WIND).map(|k| {
        let a = &m.arms[WIND_ARM[k]];
        format!("vec4({}, {}, {}, {})", f(a.w[0]), f(a.w[1]), f(a.w[2]), f(a.w[3]))
    }).collect();
    println!("const vec4 GM_WIND_W[GM_N_WIND] = vec4[GM_N_WIND]({});", w.join(", "));
    println!("const int GM_ARM_MEAN_N = {ARM_MEAN_N};");
    let mean: Vec<String> = m.arm_mean.iter().map(|a| format!("vec4({}, {}, {}, {})", f(a[0]), f(a[1]), f(a[2]), f(a[3]))).collect();
    println!("const vec4 GM_ARM_MEAN[GM_ARM_MEAN_N] = vec4[GM_ARM_MEAN_N]({});", mean.join(", "));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "glsl") {
        section_glsl();
        return;
    }
    let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
    let t = Instant::now();
    let g = Galaxy::new(vec![], f64::NEG_INFINITY);
    println!("Galaxy::new: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    if want("model") {
        section_model(&g);
    }
    if want("pops") {
        section_pops(&g);
    }
    if want("local") {
        section_local(&g);
    }
    if want("counts") {
        section_counts(&g);
    }
    if want("perf") {
        section_perf(&g);
    }
    if want("hr") {
        section_hr(&g);
    }
    if want("maps") {
        section_maps(&g);
    }
}
