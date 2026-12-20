//! Diagnósticos da LUZ NÃO RESOLVIDA: coerência da tabela com a geração, teste de conservação
//! (estrelas desenhadas + luz não resolvida = constante), mapas do céu e erro do laço rápido.
//!
//! cargo run --release -p sv-galaxy --example unresolved --target-dir target/agent-galaxy [-- seções]
//! Seções: table conserve dust sky fast groups (padrão: todas); probe (só se pedida);
//! `galaxy <tag>` (só ela: estrutura espiral vista de fora, mapas de face das populações);
//! `views <tag>` (só ela: vistas de fora e do Sol + mapa de face da poeira, `*_<tag>.png`).

use std::f64::consts::{PI, TAU};
use std::path::PathBuf;
use std::time::Instant;

use glam::DVec3;
use rayon::prelude::*;
use sv_core::color::{build_color_lut, DEFAULT_WHITE_K};
use sv_core::frame::SUN_POS;
use sv_core::octree::{NodeKey, ROOT_HALF};
use sv_core::photometry::{abs_mag_from_lum_v, M_SUN_V};
use sv_galaxy::model::{extinction_av, N_POP, POP_NAMES};
use sv_galaxy::{ChunkKey, Galaxy, EXT_K_RGB, FAINT_LUM_N, N_BANDS};

type Lut = [[f32; 4]; 256];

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

/// Curva de transferência sRGB (linear → código de 8 bits).
fn srgb(x: f64) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let y = if x <= 0.003_130_8 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (y * 255.0 + 0.5) as u8
}

fn lum_y(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Cor (sRGB linear, Y = 1) de uma temperatura, como o shader das estrelas: LUT interpolada.
fn lut_color(lut: &Lut, teff: f32) -> [f64; 3] {
    let x = sv_core::types::teff_code(teff) as f64 / 257.0;
    let i = (x as usize).min(254);
    let f = x - i as f64;
    std::array::from_fn(|c| lut[i][c] as f64 * (1.0 - f) + lut[i + 1][c] as f64 * f)
}

/// Brilho superficial em mag/arcsec² (V) de uma radiância em L☉V·pc⁻²·sr⁻¹.
fn mu_v(radiance: f64) -> f64 {
    let arcsec2 = (PI / 648_000.0f64).powi(2);
    M_SUN_V - 2.5 * (radiance * arcsec2 * 4.0 * PI * 100.0).log10()
}

/// Região do céu: cone de semiabertura `half_deg` em torno de `axis` (180° = céu inteiro).
#[derive(Clone, Copy)]
struct Cone {
    axis: DVec3,
    half_deg: f64,
}

impl Cone {
    fn cos_half(&self) -> f64 {
        if self.half_deg >= 180.0 { -1.0 } else { self.half_deg.to_radians().cos() }
    }
}

#[derive(Clone, Default)]
struct Resolved {
    flux: Vec<[f64; 3]>,
    var: Vec<f64>,
    count: Vec<u64>,
}

/// Σ L/(4πd²) (sRGB linear) das estrelas GERADAS com V ≤ m_lim dentro do cone, para cada m_lim
/// (crescentes), mais a variância de Poisson composta Σ f² da luminância e a contagem.
fn resolved_flux(g: &Galaxy, lut: &Lut, cam: DVec3, cone: Cone, m_lims: &[f64], dust: bool) -> Resolved {
    let n = m_lims.len();
    let thr: Vec<f64> = m_lims.iter().map(|m| 10f64.powf(-0.4 * (m - M_SUN_V)) / 100.0).collect();
    let thr_min = thr[n - 1];
    let sel = g.select_chunks(cam, m_lims[n - 1], f64::INFINITY, 3.0);
    let cos_half = cone.cos_half();
    let half = cone.half_deg.to_radians();
    let zero = || Resolved { flux: vec![[0.0; 3]; n], var: vec![0.0; n], count: vec![0; n] };
    sel.chunks
        .par_iter()
        .fold(zero, |mut acc, &ck: &ChunkKey| {
            if cone.half_deg < 180.0 {
                let v = ck.node.center() - cam;
                let (d, r) = (v.length(), ck.node.half_size() * 3f64.sqrt());
                if d > r && (v.dot(cone.axis) / d).clamp(-1.0, 1.0).acos() > half + (r / d).asin() {
                    return acc;
                }
            }
            for s in g.generate_chunk(ck) {
                let v = s.pos - cam;
                let d2 = v.length_squared();
                let e = s.lum_v as f64 / d2;
                if e < thr_min || v.dot(cone.axis) < cos_half * d2.sqrt() {
                    continue;
                }
                let (mut ev, mut trans) = (e, [1.0; 3]);
                if dust {
                    let av = extinction_av(cam, s.pos);
                    ev = e * 10f64.powf(-0.4 * av);
                    trans = EXT_K_RGB.map(|k| 10f64.powf(-0.4 * k * av));
                }
                let col = lut_color(lut, s.teff);
                for k in 0..n {
                    if ev >= thr[k] {
                        for c in 0..3 {
                            acc.flux[k][c] += e * col[c] * trans[c] / (4.0 * PI);
                        }
                        acc.var[k] += (ev / (4.0 * PI)).powi(2);
                        acc.count[k] += 1;
                    }
                }
            }
            acc
        })
        .reduce(zero, |mut a, b| {
            for k in 0..n {
                for c in 0..3 {
                    a.flux[k][c] += b.flux[k][c];
                }
                a.var[k] += b.var[k];
                a.count[k] += b.count[k];
            }
            a
        })
}

/// ∫ radiância não resolvida dΩ no cone, para cada m_lim: `n_mu` anéis uniformes em θ (resolução
/// fina junto ao eixo, onde costuma estar o centro galáctico) × `n_phi` azimutes, ponto médio.
fn unresolved_flux(g: &Galaxy, table: &[[f32; 4]], cam: DVec3, cone: Cone, m_lims: &[f64], dust: bool, n_mu: usize, n_phi: usize) -> Vec<[f64; 3]> {
    let w = cone.axis;
    let u = w.any_orthonormal_vector();
    let v = w.cross(u);
    let half = cone.half_deg.to_radians().min(PI);
    let n = m_lims.len();
    let sum = (0..n_mu * n_phi)
        .into_par_iter()
        .fold(
            || vec![[0.0f64; 3]; n],
            |mut acc, idx| {
                let (i, j) = (idx / n_phi, idx % n_phi);
                let (th0, th1) = (i as f64 / n_mu as f64 * half, (i + 1) as f64 / n_mu as f64 * half);
                let theta = 0.5 * (th0 + th1);
                let ring = TAU * (th0.cos() - th1.cos()) / n_phi as f64; // ângulo sólido da célula
                let phi = (j as f64 + 0.5) / n_phi as f64 * TAU;
                let dir = w * theta.cos() + (u * phi.cos() + v * phi.sin()) * theta.sin();
                let mut out = vec![[0.0; 3]; n];
                g.unresolved_radiance_multi(cam, dir, m_lims, dust, table, &mut out);
                for k in 0..n {
                    for c in 0..3 {
                        acc[k][c] += out[k][c] * ring;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n],
            |mut a, b| {
                for k in 0..n {
                    for c in 0..3 {
                        a[k][c] += b[k][c];
                    }
                }
                a
            },
        );
    sum
}

/// Coerência da tabela com o que `generate_chunk` sorteia: Σ L das estrelas geradas mais fracas
/// que M numa caixa grande contra Σ_pop N_pop · Λ_pop(M).
fn section_table(g: &Galaxy, lut: &Lut, table: &[[f32; 4]]) {
    println!("\n== Tabela de luz fraca × estrelas geradas ==");
    for p in 0..N_POP {
        let t = g.faint_lum_table(p);
        let last = g.faint_teff_table(p)[(FAINT_LUM_N - 1) * sv_galaxy::FAINT_TEFF_N..].iter().map(|&v| v as f64).sum::<f64>();
        let c = table[p * FAINT_LUM_N];
        println!(
            "  {:<11} L_V/estrela total {:.5} (M_V>6.5: {:.5}; M_V>12: {:.6}); além de M_V=25: {:.2e}; cor total rgb = ({:.3}, {:.3}, {:.3})",
            POP_NAMES[p],
            t[0],
            g.mean_lum_fainter_than(p, 6.5),
            g.mean_lum_fainter_than(p, 12.0),
            last,
            c[0] / c[3],
            c[1] / c[3],
            c[2] / c[3]
        );
    }
    let cuts = [25.0, 17.0, 14.0, 11.0, 9.0, 7.0, 5.5, 4.0, 2.0, 0.0, -2.0, -12.0];
    for (name, node) in [
        ("caixa de 512 pc no Sol", NodeKey::containing(SUN_POS, 7).unwrap()),
        ("caixa de 128 pc no bojo", NodeKey::containing(DVec3::new(300.0, -200.0, 150.0), 9).unwrap()),
        ("caixa de 2 kpc no halo", NodeKey::containing(DVec3::new(9000.0, 12000.0, 7000.0), 5).unwrap()),
    ] {
        let t0 = Instant::now();
        let n_pop = g.expected_node_stars(node);
        // soma (V e rgb) das estrelas geradas mais fracas que cada corte
        let zero = || (vec![[0.0f64; 4]; cuts.len()], 0u64);
        let (sums, count) = (0..N_BANDS)
            .into_par_iter()
            .map(|band| {
                let mut acc = zero();
                // bandas fracas em pedaços menores para não alocar demais de uma vez
                let sub = if g.expected_chunk_count(ChunkKey { band: band as u8, node }) > 4e6 { 2 } else { 0 };
                let n = 1u32 << sub;
                for i in 0..n * n * n {
                    let k = NodeKey { level: node.level + sub, x: (node.x << sub) + (i & (n - 1)), y: (node.y << sub) + ((i >> sub) & (n - 1)), z: (node.z << sub) + (i >> (2 * sub)) };
                    for s in g.generate_chunk(ChunkKey { band: band as u8, node: k }) {
                        let mv = abs_mag_from_lum_v(s.lum_v as f64);
                        let col = lut_color(lut, s.teff);
                        acc.1 += 1;
                        for (ci, &cut) in cuts.iter().enumerate() {
                            if mv > cut {
                                let l = s.lum_v as f64;
                                acc.0[ci][0] += l * col[0];
                                acc.0[ci][1] += l * col[1];
                                acc.0[ci][2] += l * col[2];
                                acc.0[ci][3] += l;
                            }
                        }
                    }
                }
                acc
            })
            .reduce(zero, |mut a, b| {
                for i in 0..cuts.len() {
                    for c in 0..4 {
                        a.0[i][c] += b.0[i][c];
                    }
                }
                a.1 += b.1;
                a
            });
        let expect_n: f64 = n_pop.iter().sum();
        println!("  {name}: {count} estrelas geradas (esperado {expect_n:.0}), {:.1} s", t0.elapsed().as_secs_f64());
        println!("    {:>6} {:>13} {:>13} {:>8}   razão por canal (R, G, B)", "M_V >", "Σ L gerado", "N·tabela", "razão");
        for (ci, &cut) in cuts.iter().enumerate() {
            let x = ((cut - sv_galaxy::FAINT_LUM_MV_MIN) / sv_galaxy::FAINT_LUM_MV_STEP).round() as usize;
            let mut e = [0.0f64; 4];
            for p in 0..N_POP {
                for c in 0..4 {
                    e[c] += n_pop[p] * table[p * FAINT_LUM_N + x][c] as f64;
                }
            }
            let s = sums[ci];
            let r = |a: f64, b: f64| if b > 0.0 { a / b } else { f64::NAN };
            println!("    {cut:>6.1} {:>13.5e} {:>13.5e} {:>8.4}   ({:.4}, {:.4}, {:.4})", s[3], e[3], r(s[3], e[3]), r(s[0], e[0]), r(s[1], e[1]), r(s[2], e[2]));
        }
    }
}

const M_LIMS: [f64; 4] = [6.0, 9.0, 12.0, 15.0];

fn cameras() -> Vec<(&'static str, DVec3)> {
    vec![
        ("Sol", SUN_POS),
        ("2 kpc acima do disco", SUN_POS + DVec3::new(0.0, 0.0, 2000.0)),
        ("bojo", DVec3::new(300.0, -200.0, 150.0)),
        ("30 kpc de fora", DVec3::new(-15000.0, 10000.0, 24000.0).normalize() * 30000.0),
        ("100 kpc de fora", DVec3::new(60000.0, -30000.0, 74000.0).normalize() * 100_000.0),
    ]
}

/// Uma linha do teste de conservação: total(m_lim) = resolvido + não resolvido.
#[allow(clippy::too_many_arguments)]
fn conserve_case(g: &Galaxy, lut: &Lut, table: &[[f32; 4]], cam_name: &str, cam: DVec3, reg_name: &str, cone: Cone, m_lims: &[f64], dust: bool, n_mu: usize, n_phi: usize) {
    let t0 = Instant::now();
    let mut all = vec![f64::NEG_INFINITY];
    all.extend_from_slice(m_lims);
    let unres = unresolved_flux(g, table, cam, cone, &all, dust, n_mu, n_phi);
    let t_un = t0.elapsed().as_secs_f64();
    let res = resolved_flux(g, lut, cam, cone, m_lims, dust);
    let total0 = unres[0];
    let y0 = lum_y(total0);
    println!(
        "  {cam_name} | {reg_name}{}: total(−∞) = {:.5e} L☉V/pc² (m_V = {:.2}); cor rgb/Y = ({:.3}, {:.3}, {:.3})  [{:.1} s raios + {:.1} s estrelas]",
        if dust { " | COM POEIRA" } else { "" },
        y0,
        sv_core::photometry::apparent_mag_from_irradiance(y0),
        total0[0] / y0,
        total0[1] / y0,
        total0[2] / y0,
        t_un,
        t0.elapsed().as_secs_f64() - t_un
    );
    println!("    {:>6} {:>12} {:>12} {:>12} {:>9} {:>9} {:>8} {:>9}   desvio por canal R/G/B (%)", "m_lim", "estrelas", "resolvido", "não resolv.", "total/T∞", "desvio %", "σ_P %", "fatia %");
    for (k, &m) in m_lims.iter().enumerate() {
        let r = res.flux[k];
        let u = unres[k + 1];
        let tot: [f64; 3] = std::array::from_fn(|c| r[c] + u[c]);
        let dev = |c: usize| 100.0 * (tot[c] / total0[c] - 1.0);
        // fatia (m_lim anterior, m_lim]: luz das estrelas geradas × luz que saiu da parte não resolvida
        let prev_r = if k == 0 { 0.0 } else { lum_y(res.flux[k - 1]) };
        let slice = 100.0 * ((lum_y(r) - prev_r) / (lum_y(unres[k]) - lum_y(u)) - 1.0);
        println!(
            "    {m:>6.1} {:>12} {:>12.5e} {:>12.5e} {:>9.4} {:>+9.2} {:>8.2} {:>+9.2}   {:+.2} / {:+.2} / {:+.2}",
            res.count[k],
            lum_y(r),
            lum_y(u),
            lum_y(tot) / y0,
            100.0 * (lum_y(tot) / y0 - 1.0),
            100.0 * res.var[k].sqrt() / y0,
            slice,
            dev(0),
            dev(1),
            dev(2)
        );
    }
}

fn section_conserve(g: &Galaxy, lut: &Lut, table: &[[f32; 4]]) {
    println!("\n== Conservação: estrelas com V ≤ m_lim + luz não resolvida (sem poeira) ==");
    println!("  luminosidade V total do modelo: {:.4e} L☉V", g.total_lum_v());
    let gc = |cam: DVec3| (-cam).normalize();
    for (name, cam) in cameras() {
        let inside = name == "Sol" || name == "2 kpc acima do disco" || name == "bojo";
        if inside {
            // céu inteiro (no bojo só até m_lim = 12: além disso são bilhões de estrelas)
            let lims: &[f64] = if name == "bojo" { &M_LIMS[..3] } else { &M_LIMS };
            conserve_case(g, lut, table, name, cam, "céu inteiro", Cone { axis: DVec3::Z, half_deg: 180.0 }, lims, false, 360, 720);
            let to_gc = if name == "bojo" { DVec3::new(0.3, 0.8, 0.1).normalize() } else { gc(cam) };
            for (reg, axis, half) in [("cone 15° centro", to_gc, 15.0), ("cone 15° anticentro", -DVec3::X, 15.0), ("cone 15° polo norte", DVec3::Z, 15.0)] {
                conserve_case(g, lut, table, name, cam, reg, Cone { axis, half_deg: half }, lims, false, 96, 192);
            }
        } else {
            let d = cam.length();
            // cone que contém todo o cubo raiz (céu inteiro se a câmera estiver dentro dele)
            let half = if d > ROOT_HALF * 3f64.sqrt() { (ROOT_HALF * 3f64.sqrt() / d).asin().to_degrees() } else { 180.0 };
            let cone = Cone { axis: gc(cam), half_deg: half };
            conserve_case(g, lut, table, name, cam, if half < 180.0 { "cone com o cubo raiz inteiro" } else { "céu inteiro" }, cone, &M_LIMS, false, 512, 1024);
            // referências independentes: L_total/(4πd²) e a soma na malha de contagem (nós de nível 7)
            let naive = g.total_lum_v() / (4.0 * PI * d * d);
            let mean_lum: Vec<f64> = (0..N_POP).map(|p| g.population(p).mean_lum_v).collect();
            let n = 1u32 << 7;
            let lattice: f64 = (0..n * n * n)
                .into_par_iter()
                .map(|i| {
                    let k = NodeKey { level: 7, x: i & (n - 1), y: (i >> 7) & (n - 1), z: i >> 14 };
                    let e = g.expected_node_stars(k);
                    let l: f64 = (0..N_POP).map(|p| e[p] * mean_lum[p]).sum();
                    l / (4.0 * PI * k.center().distance_squared(cam))
                })
                .sum();
            println!("    referências: L_total/(4πd²) = {naive:.5e}; Σ nós da malha L/(4πd²) = {lattice:.5e} L☉V/pc²");
            conserve_case(g, lut, table, name, cam, "cone 10° centro", Cone { axis: gc(cam), half_deg: 10.0 }, &M_LIMS, false, 192, 384);
        }
    }
}

/// Sonda: o cone polar do bojo dá −2.5%; ruído das poucas estrelas mais brilhantes ou sistemático?
fn section_probe(g: &Galaxy, lut: &Lut, table: &[[f32; 4]]) {
    println!("\n== Sonda: cones a partir do bojo ==");
    let cam = DVec3::new(300.0, -200.0, 150.0);
    for (reg, axis, half) in [("cone 15° polo norte", DVec3::Z, 15.0), ("cone 15° polo sul", -DVec3::Z, 15.0), ("cone 40° polo norte", DVec3::Z, 40.0), ("cone 40° polo sul", -DVec3::Z, 40.0)] {
        conserve_case(g, lut, table, "bojo", cam, reg, Cone { axis, half_deg: half }, &M_LIMS[..3], false, 96, 192);
    }
    conserve_case(g, lut, table, "Sol", SUN_POS, "cone 10° l=80° (sem poeira)", Cone { axis: gal_dir(80.0, 0.0), half_deg: 10.0 }, &M_LIMS[..3], false, 128, 256);
}

fn section_dust(g: &Galaxy, lut: &Lut, table: &[[f32; 4]]) {
    println!("\n== Conservação COM POEIRA (estrelas atenuadas por extinction_av, corte pela magnitude extinta) ==");
    let cam = SUN_POS;
    // céu inteiro: o menor ruído de Poisson (as estrelas brilhantes raras se compensam)
    conserve_case(g, lut, table, "Sol", cam, "céu inteiro", Cone { axis: DVec3::Z, half_deg: 180.0 }, &M_LIMS[..3], true, 360, 720);
    for (reg, axis, half, lims) in [
        ("cone 10° centro", DVec3::X, 10.0, &M_LIMS[..3]),
        ("cone 10° l=80° b=0 (Cisne)", DVec3::new(80f64.to_radians().cos(), 80f64.to_radians().sin(), 0.0), 10.0, &M_LIMS[..3]),
        ("cone 15° polo norte", DVec3::Z, 15.0, &M_LIMS[..]),
    ] {
        conserve_case(g, lut, table, "Sol", cam, reg, Cone { axis, half_deg: half }, lims, true, 128, 256);
    }
    // controle: o mesmo cone do Cisne SEM poeira separa o ruído de Poisson das estrelas brilhantes
    // (que é o mesmo nos dois casos) de um erro da extinção
    let cyg = DVec3::new(80f64.to_radians().cos(), 80f64.to_radians().sin(), 0.0);
    conserve_case(g, lut, table, "Sol", cam, "cone 10° l=80° b=0 (Cisne), SEM poeira (controle)", Cone { axis: cyg, half_deg: 10.0 }, &M_LIMS[..3], false, 128, 256);
}

/// Direção de coordenadas galácticas (graus) vistas do Sol: +X = l 0°, +Y = l 90°, +Z = polo norte.
fn gal_dir(l_deg: f64, b_deg: f64) -> DVec3 {
    let (l, b) = (l_deg.to_radians(), b_deg.to_radians());
    DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin())
}

fn section_sky(g: &Galaxy, table: &[[f32; 4]]) {
    println!("\n== Céu inteiro visto do Sol: luz não resolvida para m_lim = 6.5 ==");
    // extinção do modelo em direções de referência (para ler os brilhos com poeira)
    for (label, l, b, d) in [("janela de Baade, até 8 kpc", 1.0, -3.9, 8000.0), ("Sagitário (l 3°, b −3°), até 8 kpc", 3.0, -3.0, 8000.0), ("l 90° b 0°, até 2 kpc", 90.0, 0.0, 2000.0), ("anticentro b 0°, até 2 kpc", 180.0, 0.0, 2000.0), ("l 30° b 0°, até 4 kpc", 30.0, 0.0, 4000.0)] {
        println!("  A_V {label:<36} = {:.2} mag", extinction_av(SUN_POS, SUN_POS + gal_dir(l, b) * d));
    }
    let (w, h) = (1024usize, 512usize);
    let m_lim = 6.5;
    // exposição (branco, mag/arcsec² em V): sem poeira o centro é ~4 mag mais brilhante
    let white_of = |mu: f64| {
        let arcsec2 = (PI / 648_000.0f64).powi(2);
        10f64.powf(-0.4 * (mu - M_SUN_V)) / (arcsec2 * 4.0 * PI * 100.0)
    };
    for (dust, name, white_mu) in [(false, "sky_unresolved.png", 18.0), (true, "sky_unresolved_dust.png", 20.0)] {
        let white = white_of(white_mu);
        let t0 = Instant::now();
        // [0] = toda a luz (m_lim = −∞), [1] = não resolvida para m_lim
        let both: Vec<[[f64; 3]; 2]> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                // l cresce para a esquerda, centro galáctico no meio; b = +90° no topo
                let l = 180.0 - (x as f64 + 0.5) / w as f64 * 360.0;
                let b = 90.0 - (y as f64 + 0.5) / h as f64 * 180.0;
                let mut out = [[0.0; 3]; 2];
                g.unresolved_radiance_multi(SUN_POS, gal_dir(l, b), &[f64::NEG_INFINITY, m_lim], dust, table, &mut out);
                out
            })
            .collect();
        let px: Vec<[f64; 3]> = both.iter().map(|c| c[1]).collect();
        let tot: Vec<[f64; 3]> = both.iter().map(|c| c[0]).collect();
        let mut img = vec![0u8; w * h * 3];
        for (i, c) in px.iter().enumerate() {
            for k in 0..3 {
                img[i * 3 + k] = srgb(c[k] / white);
            }
        }
        println!("  {} ({:.1} s), branco = {white_mu} mag/arcsec²:", if dust { "COM poeira" } else { "SEM poeira" }, t0.elapsed().as_secs_f64());
        save_png(name, w, h, &img);
        println!("    {:<44} {:>18} {:>18}", "janela", "m_lim 6.5", "toda a luz (−∞)");
        // brilho superficial: média da luminância numa janela (graus) em torno de (l, b)
        let mean_of = |px: &[[f64; 3]], l0: f64, b0: f64, dl: f64, db: f64| {
            let (mut s, mut n) = (0.0, 0.0);
            for y in 0..h {
                let b = 90.0 - (y as f64 + 0.5) / h as f64 * 180.0;
                if (b - b0).abs() > db {
                    continue;
                }
                for x in 0..w {
                    let l = 180.0 - (x as f64 + 0.5) / w as f64 * 360.0;
                    let d = (l - l0 + 540.0).rem_euclid(360.0) - 180.0;
                    if d.abs() <= dl {
                        let wgt = b.to_radians().cos();
                        s += lum_y(px[y * w + x]) * wgt;
                        n += wgt;
                    }
                }
            }
            s / n
        };
        let mean = |l0: f64, b0: f64, dl: f64, db: f64| (mean_of(&px, l0, b0, dl, db), mean_of(&tot, l0, b0, dl, db));
        let all = mean(0.0, 0.0, 180.0, 90.0);
        println!(
            "    média do céu inteiro: {:.2} | {:.2} mag/arcsec² (fluxo total m_V = {:.2} | {:.2})",
            mu_v(all.0),
            mu_v(all.1),
            sv_core::photometry::apparent_mag_from_irradiance(all.0 * 4.0 * PI),
            sv_core::photometry::apparent_mag_from_irradiance(all.1 * 4.0 * PI)
        );
        for (label, l0, b0, dl, db) in [
            ("polo norte galáctico (b > 80°)", 0.0, 85.0, 180.0, 5.0),
            ("polo sul galáctico (b < −80°)", 0.0, -85.0, 180.0, 5.0),
            ("|b| = 30° (média em l)", 0.0, 30.0, 180.0, 1.0),
            ("|b| = 10° (média em l)", 0.0, 10.0, 180.0, 1.0),
            ("plano |b|<5°, média em l", 0.0, 0.0, 180.0, 5.0),
            ("plano, anticentro (l 180°±10°, |b|<2°)", 180.0, 0.0, 10.0, 2.0),
            ("plano, anticentro (l 180°±10°, |b|<5°)", 180.0, 0.0, 10.0, 5.0),
            ("plano, l = 90° (Cisne), |b|<2°", 90.0, 0.0, 10.0, 2.0),
            ("plano, l = 90° (Cisne), |b|<5°", 90.0, 0.0, 10.0, 5.0),
            ("plano, l = 270° (Vela), |b|<5°", 270.0, 0.0, 10.0, 5.0),
            ("plano, l = 30° (Escudo/Águia), |b|<5°", 30.0, 0.0, 5.0, 5.0),
            ("plano, l = 330° (Norma), |b|<5°", 330.0, 0.0, 5.0, 5.0),
            ("nuvem de Sagitário (l 3°, b −3°, ±2°)", 3.0, -3.0, 2.0, 2.0),
            ("janela de Baade (l 1°, b −3.9°, ±0.5°)", 1.0, -3.9, 0.5, 0.5),
            ("centro galáctico (±1°)", 0.0, 0.0, 1.0, 1.0),
        ] {
            let v = mean(l0, b0, dl, db);
            println!("    {label:<44} {:>6.2} ({:>6.1} S10) {:>6.2} ({:>6.1} S10)", mu_v(v.0), 10f64.powf(-0.4 * (mu_v(v.0) - 27.78)), mu_v(v.1), 10f64.powf(-0.4 * (mu_v(v.1) - 27.78)));
        }
        let (imax, vmax) = px.iter().enumerate().map(|(i, c)| (i, lum_y(*c))).fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        println!(
            "    pixel mais brilhante: l = {:.1}°, b = {:.1}°: {:.2} mag/arcsec²",
            180.0 - ((imax % w) as f64 + 0.5) / w as f64 * 360.0,
            90.0 - ((imax / w) as f64 + 0.5) / h as f64 * 180.0,
            mu_v(vmax)
        );
    }
}

/// Braços de Reid et al. 2019 (ApJ 885, 131), Tabela 2: (nome, β mín, β máx, β_kink, R_kink kpc,
/// ψ< (β < β_kink), ψ> (β > β_kink)), graus; β = azimute galactocêntrico, 0 na direção do Sol,
/// crescendo no sentido da rotação. ln(R/R_kink) = −(β − β_kink)·tan ψ. R0 deles = 8.15 kpc.
const REID19: [(&str, f64, f64, f64, f64, f64, f64); 7] = [
    ("3-kpc", 15.0, 18.0, 15.0, 3.52, -4.2, -4.2),
    ("Norma", 5.0, 54.0, 18.0, 4.46, -1.0, 19.5),
    ("Sct-Cen", 0.0, 104.0, 23.0, 4.91, 14.1, 12.1),
    ("Sgr-Car", 2.0, 97.0, 24.0, 6.04, 17.1, 1.0),
    ("Local", -8.0, 34.0, 9.0, 8.26, 11.4, 11.4),
    ("Perseus", -23.0, 115.0, 40.0, 8.87, 10.3, 8.7),
    ("Outer", -16.0, 71.0, 18.0, 12.24, 3.0, 9.4),
];

/// Tom: asinh por canal máximo (preserva o matiz), branco = 1, `a` = compressão.
fn tone(c: [f64; 3], a: f64) -> [u8; 3] {
    let m = c[0].max(c[1]).max(c[2]);
    if m <= 0.0 {
        return [0; 3];
    }
    let k = (m * a).asinh() / a.asinh() / m;
    [srgb(c[0] * k), srgb(c[1] * k), srgb(c[2] * k)]
}

/// Vistas da GALÁXIA (estrutura espiral): estrelas com V (extinta) ≤ m_lim desenhadas como pontos
/// + luz não resolvida (laço rápido) com poeira, de fora a 30 kpc, de face e oblíqua; mapas de face
/// da densidade de superfície das populações jovem e velha do modelo (o que a geração sorteia), e
/// a jovem com os braços de Reid+2019 por cima. Arquivos `gal_<nome>_<tag>.png`.
fn section_galaxy(g: &Galaxy, lut: &Lut, table: &[[f32; 4]], tag: &str) {
    println!("\n== Galáxia vista de fora: estrelas + luz não resolvida, com poeira — tag '{tag}' ==");
    let white_of = |mu: f64| {
        let arcsec2 = (PI / 648_000.0f64).powi(2);
        10f64.powf(-0.4 * (mu - M_SUN_V)) / (arcsec2 * 4.0 * PI * 100.0)
    };
    let m_lim = 14.0;
    let obl = DVec3::new(0.0, -30000.0, 12000.0);
    // (nome, câmera, direção, "cima" de referência, FOV horizontal, largura, altura, branco mag/arcsec²)
    let views = [
        ("faceon30", DVec3::new(0.0, 0.0, 30000.0), DVec3::NEG_Z, DVec3::X, 62.0f64, 900usize, 900usize, 21.0),
        ("oblique30", obl, (-obl).normalize(), DVec3::Z, 60.0, 960, 540, 21.0),
    ];
    for (name, cam, f, upr, fov, w, h, white_mu) in views {
        let t0 = Instant::now();
        let white = white_of(white_mu);
        let right = f.cross(upr).normalize();
        let up = right.cross(f);
        let tx = (fov.to_radians() * 0.5).tan();
        let ty = tx * h as f64 / w as f64;
        let mut px: Vec<[f64; 3]> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let nx = (x as f64 + 0.5) / w as f64 * 2.0 - 1.0;
                let ny = 1.0 - (y as f64 + 0.5) / h as f64 * 2.0;
                let d = (f + right * (nx * tx) + up * (ny * ty)).normalize();
                g.unresolved_radiance_fast(cam, d, m_lim, true, table, 0.5, 1024, 0.5).0
            })
            .collect();
        let t_unres = t0.elapsed().as_secs_f64();
        // estrelas: extinção só no trecho dentro da laje |z| < 2.5 kpc (fora dela não há poeira)
        let sel = g.select_chunks(cam, m_lim, f64::INFINITY, 3.0);
        let pix_sr = (2.0 * tx / w as f64) * (2.0 * ty / h as f64);
        let stars: Vec<(usize, [f64; 3])> = sel
            .chunks
            .par_iter()
            .flat_map_iter(|k| {
                g.generate_chunk(*k).into_iter().filter_map(|s| {
                    let v = s.pos - cam;
                    let dist = v.length();
                    let m0 = sv_core::photometry::apparent_mag(s.abs_mag(), dist);
                    if m0 > m_lim {
                        return None;
                    }
                    let dz = f.dot(v);
                    if dz <= 0.0 {
                        return None;
                    }
                    let (sx, sy) = (right.dot(v) / dz / tx, up.dot(v) / dz / ty);
                    if sx.abs() >= 1.0 || sy.abs() >= 1.0 {
                        return None;
                    }
                    let zc = 2500.0;
                    let (za, zb) = (cam.z, s.pos.z);
                    let a = if (za.abs() > zc) && (zb.abs() > zc) && za * zb > 0.0 {
                        0.0
                    } else {
                        let ta = if za.abs() > zc { ((za.signum() * zc - za) / (zb - za)).clamp(0.0, 1.0) } else { 0.0 };
                        extinction_av(cam + v * ta, s.pos)
                    };
                    if m0 + a > m_lim {
                        return None;
                    }
                    let flux = s.lum_v as f64 / (4.0 * PI * dist * dist) * 10f64.powf(-0.4 * a);
                    let c = lut_color(lut, s.teff);
                    let t: [f64; 3] = std::array::from_fn(|i| 10f64.powf(-0.4 * a * EXT_K_RGB[i]) / 10f64.powf(-0.4 * a));
                    let (ix, iy) = (((sx + 1.0) * 0.5 * w as f64) as usize, ((1.0 - sy) * 0.5 * h as f64) as usize);
                    Some((iy.min(h - 1) * w + ix.min(w - 1), std::array::from_fn(|i| flux * c[i] * t[i] / pix_sr)))
                })
            })
            .collect();
        let (mut l_st, mut l_un) = (0.0, 0.0);
        for c in &px {
            l_un += lum_y(*c) * pix_sr;
        }
        for (i, c) in &stars {
            l_st += lum_y(*c) * pix_sr;
            for k in 0..3 {
                px[*i][k] += c[k];
            }
        }
        let img: Vec<u8> = px.iter().flat_map(|c| tone([c[0] / white, c[1] / white, c[2] / white], 6.0)).collect();
        println!(
            "  {name}: {} estrelas V ≤ {m_lim} (luz {:.1}% do quadro) | não resolvida {:.1} s, total {:.1} s",
            stars.len(),
            100.0 * l_st / (l_st + l_un),
            t_unres,
            t0.elapsed().as_secs_f64()
        );
        save_png(&format!("gal_{name}_{tag}.png"), w, h, &img);
    }
    // Mapas de face da densidade de superfície (coluna) do modelo, ±16 kpc, Sol embaixo, l = 90° à
    // esquerda (como os mapas publicados vistos do polo norte).
    let n = 1000usize;
    let r = 16000.0;
    let m = sv_galaxy::model::model();
    let cols: Vec<[f64; 4]> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let (ix, iy) = (i % n, i / n);
            let y = r - (ix as f64 + 0.5) / n as f64 * 2.0 * r;
            let x = r - (iy as f64 + 0.5) / n as f64 * 2.0 * r;
            let s = m.disk_surface(x, y);
            std::array::from_fn(|p| 2.0 * s[p] * sv_galaxy::model::DISK_HZ[p])
        })
        .collect();
    let to_px = |x: f64, y: f64| (((r - y) / (2.0 * r) * n as f64) as i64, ((r - x) / (2.0 * r) * n as f64) as i64);
    let mark_sun = |img: &mut Vec<u8>| {
        let (sx, sy) = to_px(SUN_POS.x, SUN_POS.y);
        for d in -8i64..=8 {
            if d.abs() < 3 {
                continue;
            }
            for (x, y) in [(sx + d, sy), (sx, sy + d)] {
                if x >= 0 && y >= 0 && (x as usize) < n && (y as usize) < n {
                    let i = (y as usize * n + x as usize) * 3;
                    img[i..i + 3].copy_from_slice(&[40, 255, 40]);
                }
            }
        }
    };
    for (pop, name, dex) in [(0usize, "young", 2.5), (2usize, "old", 1.5)] {
        let mut v: Vec<f64> = cols.iter().map(|c| c[pop]).collect();
        let mut sorted = v.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let top = sorted[sorted.len() * 999 / 1000];
        for x in v.iter_mut() {
            *x = ((*x / top).max(1e-12).log10() / dex + 1.0).clamp(0.0, 1.0);
        }
        let mut img: Vec<u8> = v.iter().flat_map(|&t| { let b = (t * 255.0) as u8; [b, b, b] }).collect();
        mark_sun(&mut img);
        save_png(&format!("gal_pop_{name}_{tag}.png"), n, n, &img);
        if pop == 0 {
            // os braços de Reid+2019 (trechos ajustados aos masers) por cima, em cores
            let colors = [[255, 255, 0], [255, 80, 80], [80, 160, 255], [255, 160, 0], [80, 255, 80], [255, 80, 255], [0, 255, 255]];
            for (k, arm) in REID19.iter().enumerate() {
                let (_, b0, b1, bk, rk, pl, pg) = *arm;
                let mut b = b0;
                while b <= b1 {
                    let psi: f64 = if b < bk { pl } else { pg };
                    let rr = rk * 1000.0 * (-(b - bk).to_radians() * psi.to_radians().tan()).exp() * (sv_galaxy::model::R0 / 8150.0);
                    let phi = PI - b.to_radians();
                    let (sx, sy) = to_px(rr * phi.cos(), rr * phi.sin());
                    if sx >= 0 && sy >= 0 && (sx as usize) < n && (sy as usize) < n {
                        let i = (sy as usize * n + sx as usize) * 3;
                        img[i..i + 3].copy_from_slice(&colors[k]);
                    }
                    b += 0.05;
                }
            }
            save_png(&format!("gal_pop_young_reid19_{tag}.png"), n, n, &img);
        }
    }
}

/// Vistas em perspectiva da luz não resolvida COM poeira, pelo laço rápido (o mesmo do GLSL, passos
/// finos), e o mapa de face da coluna de poeira: diagnóstico da textura do ruído da poeira.
/// Arquivos `view_<nome>_<tag>.png` (tag = 2º argumento depois de `views`, p.ex. `before`).
fn section_views(g: &Galaxy, table: &[[f32; 4]], tag: &str) {
    println!("\n== Vistas (luz não resolvida com poeira, m_lim = −∞) — tag '{tag}' ==");
    let white_of = |mu: f64| {
        let arcsec2 = (PI / 648_000.0f64).powi(2);
        10f64.powf(-0.4 * (mu - M_SUN_V)) / (arcsec2 * 4.0 * PI * 100.0)
    };
    let to_gc = |c: DVec3| (-c).normalize();
    // (nome, câmera, direção, FOV horizontal em graus, branco em mag/arcsec²)
    let views: [(&str, DVec3, DVec3, f64, f64); 4] = [
        ("out30_oblique", DVec3::new(0.0, -30000.0, 12000.0), to_gc(DVec3::new(0.0, -30000.0, 12000.0)), 50.0, 19.0),
        ("out30_oblique_fov20", DVec3::new(0.0, -30000.0, 12000.0), to_gc(DVec3::new(0.0, -30000.0, 12000.0)), 20.0, 18.5),
        ("out30_steep", DVec3::new(-8000.0, -14000.0, 24000.0), to_gc(DVec3::new(-8000.0, -14000.0, 24000.0)), 50.0, 19.0),
        ("sun_to_gc", SUN_POS, gal_dir(0.0, 0.0), 100.0, 19.5),
    ];
    let (w, h) = (960usize, 540usize);
    for (name, cam, f, fov, white_mu) in views {
        let t0 = Instant::now();
        let white = white_of(white_mu);
        let right = f.cross(DVec3::Z).normalize();
        let up = right.cross(f);
        let tx = (fov.to_radians() * 0.5).tan();
        let ty = tx * h as f64 / w as f64;
        let px: Vec<[f64; 3]> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let nx = (x as f64 + 0.5) / w as f64 * 2.0 - 1.0;
                let ny = 1.0 - (y as f64 + 0.5) / h as f64 * 2.0;
                let d = (f + right * (nx * tx) + up * (ny * ty)).normalize();
                g.unresolved_radiance_fast(cam, d, f64::NEG_INFINITY, true, table, 0.35, 1024, 0.5).0
            })
            .collect();
        let mut img = vec![0u8; w * h * 3];
        for (i, c) in px.iter().enumerate() {
            for k in 0..3 {
                img[i * 3 + k] = srgb(c[k] / white);
            }
        }
        let mut ys: Vec<f64> = px.iter().map(|c| lum_y(*c)).collect();
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("  {name}: {:.1} s; brilho p50 {:.2} p90 {:.2} p99 {:.2} mag/arcsec² (branco {white_mu})", t0.elapsed().as_secs_f64(), mu_v(ys[ys.len() / 2]), mu_v(ys[ys.len() * 9 / 10]), mu_v(ys[ys.len() * 99 / 100]));
        save_png(&format!("view_{name}_{tag}.png"), w, h, &img);
    }
    // Mapa de face: A_V da coluna vertical inteira (|z| ≤ 1.5 kpc) em ±16 kpc, escala log de 0.01 a 10 mag.
    let t0 = Instant::now();
    let n = 1024usize;
    let m = sv_galaxy::model::model();
    let col: Vec<f64> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let (ix, iy) = (i % n, i / n);
            let x = ((ix as f64 + 0.5) / n as f64 * 2.0 - 1.0) * 16000.0;
            let y = (1.0 - (iy as f64 + 0.5) / n as f64 * 2.0) * 16000.0;
            // z = h·sinh(u): passos finos junto ao plano
            let (k, umax) = (96, (1500.0f64 / 20.0).asinh());
            let du = 2.0 * umax / k as f64;
            (0..k)
                .map(|j| {
                    let u = -umax + (j as f64 + 0.5) * du;
                    let z = 20.0 * u.sinh();
                    m.dust_av_per_pc(DVec3::new(x, y, z)) * 20.0 * u.cosh() * du
                })
                .sum::<f64>()
        })
        .collect();
    let mut img = vec![0u8; n * n * 3];
    for (i, &a) in col.iter().enumerate() {
        let t = ((a.max(1e-3).log10() + 2.0) / 3.0).clamp(0.0, 1.0);
        let v = (t * 255.0) as u8;
        img[i * 3] = v;
        img[i * 3 + 1] = v;
        img[i * 3 + 2] = v;
    }
    println!("  mapa de face da coluna de A_V (log, 0.01–10 mag): {:.1} s", t0.elapsed().as_secs_f64());
    save_png(&format!("dust_faceon_{tag}.png"), n, n, &img);
}

/// Erro do laço rápido (o do GLSL) contra a referência, por número de passos.
fn section_fast(g: &Galaxy, table: &[[f32; 4]]) {
    println!("\n== Laço rápido (transliteração do GLSL) × referência ==");
    let mut rng = sv_galaxy::rng::Rng::new(0x1234_5678_9ABC_DEF0);
    let scales = [2.0, 1.4, 1.0, 0.7, 0.5, 0.35, 0.25];
    for (name, cam) in cameras() {
        let inside = cam.length() < 20000.0;
        // direções: de dentro, céu inteiro com metade concentrada no plano; de fora, dentro do disco aparente
        let dirs: Vec<DVec3> = (0..400)
            .map(|i| {
                if inside {
                    let l = rng.f64() * 360.0;
                    let b = if i % 2 == 0 { (rng.f64() * 2.0 - 1.0).asin().to_degrees() } else { (rng.f64() * 2.0 - 1.0) * 12.0 };
                    gal_dir(l, b)
                } else {
                    let target = DVec3::new((rng.f64() * 2.0 - 1.0) * 16000.0, (rng.f64() * 2.0 - 1.0) * 16000.0, (rng.f64() * 2.0 - 1.0) * 300.0);
                    (target - cam).normalize()
                }
            })
            .collect();
        for dust in [false, true] {
            let m_lim = if inside { 6.5 } else { 11.0 };
            let t0 = Instant::now();
            let reference: Vec<[f64; 3]> = dirs.par_iter().map(|&d| g.unresolved_radiance(cam, d, m_lim, dust, table)).collect();
            let t_ref = t0.elapsed().as_secs_f64();
            let flux_ref: f64 = reference.iter().map(|c| lum_y(*c)).sum();
            print!("  {name:<21} {} m_lim {m_lim:>4}:", if dust { "c/ poeira" } else { "s/ poeira" });
            for &k in &scales {
                let fast: Vec<([f64; 3], u32)> = dirs.par_iter().map(|&d| g.unresolved_radiance_fast(cam, d, m_lim, dust, table, k, 4096, 0.5)).collect();
                let mut err: Vec<f64> = fast.iter().zip(&reference).filter(|(_, r)| lum_y(**r) > 0.0).map(|(f, r)| (lum_y(f.0) / lum_y(*r) - 1.0).abs()).collect();
                err.sort_by(|a, b| a.total_cmp(b));
                let flux: f64 = fast.iter().map(|c| lum_y(c.0)).sum();
                let (mean_n, max_n) = (fast.iter().map(|c| c.1 as f64).sum::<f64>() / fast.len() as f64, fast.iter().map(|c| c.1).max().unwrap());
                print!("\n      k={k:<4}: passos méd {mean_n:>5.1} máx {max_n:>3} | erro med {:>5.2}% p95 {:>5.1}% máx {:>6.1}% | Σ {:+.2}%", 100.0 * err[err.len() / 2], 100.0 * err[err.len() * 95 / 100], 100.0 * err[err.len() - 1], 100.0 * (flux / flux_ref - 1.0));
            }
            println!("   [ref {:.2} ms/raio]", 1e3 * t_ref / dirs.len() as f64 * rayon::current_num_threads() as f64);
        }
    }
    // custo por passo do laço rápido em CPU (1 thread)
    for dust in [false, true] {
        let t0 = Instant::now();
        let mut acc = 0.0;
        let mut n_steps = 0u64;
        let n_rays = 20_000;
        for i in 0..n_rays {
            let d = gal_dir(i as f64 * 0.37, ((i % 41) as f64 - 20.0) * 0.5);
            let (c, n) = g.unresolved_radiance_fast(SUN_POS, d, 6.5, dust, table, 1.0, 4096, 0.5);
            acc += c[1];
            n_steps += n as u64;
        }
        println!("  laço rápido em CPU (k = 1), {}: {:.1} ns/passo, {:.1} passos/raio (soma {acc:.3e})", if dust { "com poeira" } else { "sem poeira" }, t0.elapsed().as_secs_f64() * 1e9 / n_steps as f64, n_steps as f64 / n_rays as f64);
    }
    // raios pelas nuvens escuras próximas (anel de 1σ em volta do centro): erro do laço rápido
    println!("  raios pelas nuvens próximas, do Sol, com poeira, m_lim 6.5 (erro med / máx em 33 raios):");
    for c in &sv_galaxy::model::DUST_CLOUDS {
        let r = (c.sigma_short / c.d).to_degrees();
        let dirs: Vec<DVec3> = (0..33).map(|i| if i == 0 { gal_dir(c.l, c.b) } else { let a = i as f64 / 32.0 * TAU; gal_dir(c.l + r * a.cos() / c.b.to_radians().cos(), c.b + r * a.sin()) }).collect();
        let reference: Vec<f64> = dirs.par_iter().map(|&d| lum_y(g.unresolved_radiance(SUN_POS, d, 6.5, true, table))).collect();
        print!("    {:<18}", c.name);
        for k in [1.0, 0.5, 0.25] {
            let mut err: Vec<f64> = dirs.par_iter().zip(&reference).map(|(&d, r)| (lum_y(g.unresolved_radiance_fast(SUN_POS, d, 6.5, true, table, k, 4096, 0.5).0) / r - 1.0).abs()).collect();
            err.sort_by(|a, b| a.total_cmp(b));
            print!("  k={k}: {:.1}% / {:.1}%", 100.0 * err[16], 100.0 * err[32]);
        }
        println!();
    }
    // teto de passos (orçamento): erro × max_steps com k = 1, sem poeira
    println!("  teto de passos (k = 1, sem poeira, 400 raios do Sol, metade no plano):");
    let dirs: Vec<DVec3> = (0..400)
        .map(|i| {
            let b = if i % 2 == 0 { (rng.f64() * 2.0 - 1.0).asin().to_degrees() } else { (rng.f64() * 2.0 - 1.0) * 12.0 };
            gal_dir(rng.f64() * 360.0, b)
        })
        .collect();
    let reference: Vec<[f64; 3]> = dirs.par_iter().map(|&d| g.unresolved_radiance(SUN_POS, d, 6.5, false, table)).collect();
    for cap in [16u32, 24, 32, 48, 64, 96] {
        let fast: Vec<([f64; 3], u32)> = dirs.par_iter().map(|&d| g.unresolved_radiance_fast(SUN_POS, d, 6.5, false, table, 1.0, cap, 0.5)).collect();
        let mut err: Vec<f64> = fast.iter().zip(&reference).map(|(f, r)| (lum_y(f.0) / lum_y(*r) - 1.0).abs()).collect();
        err.sort_by(|a, b| a.total_cmp(b));
        println!("      max_steps {cap:>3}: erro med {:>5.2}% p95 {:>5.1}% máx {:>6.1}%", 100.0 * err[err.len() / 2], 100.0 * err[err.len() * 95 / 100], 100.0 * err[err.len() - 1]);
    }
}

/// Versão mais barata: populações agrupadas numa só linha da textura (uma busca por grupo). Cada
/// população mantém a sua luz total (Y_p(−12) vira um escalar por população) e passa a usar a
/// FORMA Λ(M)/Λ(−12) e a cor médias do grupo: de longe (tudo não resolvido) só muda a cor.
fn section_groups(g: &Galaxy, table: &[[f32; 4]]) {
    println!("\n== Agrupar populações (menos buscas na textura): erro medido ==");
    let n_stars = g.total_stars();
    let merged = |groups: &[&[usize]]| {
        let mut t = table.to_vec();
        for grp in groups {
            let norm: f64 = grp.iter().map(|&q| n_stars[q] * table[q * FAINT_LUM_N][3] as f64).sum();
            for i in 0..FAINT_LUM_N {
                let mut shape = [0.0f64; 4];
                for &q in grp.iter() {
                    for c in 0..4 {
                        shape[c] += n_stars[q] * table[q * FAINT_LUM_N + i][c] as f64 / norm;
                    }
                }
                for &p in grp.iter() {
                    t[p * FAINT_LUM_N + i] = shape.map(|v| (v * table[p * FAINT_LUM_N][3] as f64) as f32);
                }
            }
        }
        t
    };
    let variants: [(&str, Vec<&[usize]>); 4] = [
        ("4 buscas {jovem} {médio} {fino velho} {espesso+bojo+halo}", vec![&[3, 4, 5]]),
        ("3 buscas {jovem} {médio} {velhos: fino velho+espesso+bojo+halo}", vec![&[2, 3, 4, 5]]),
        ("2 buscas {jovem+médio} {velhos}", vec![&[0, 1], &[2, 3, 4, 5]]),
        ("1 busca  {todas}", vec![&[0, 1, 2, 3, 4, 5]]),
    ];
    let mut rng = sv_galaxy::rng::Rng::new(0x0BAD_5EED_1234_5678);
    for (name, cam) in cameras() {
        let inside = cam.length() < 20000.0;
        let dirs: Vec<DVec3> = (0..300)
            .map(|i| {
                if inside {
                    let b = if i % 2 == 0 { (rng.f64() * 2.0 - 1.0).asin().to_degrees() } else { (rng.f64() * 2.0 - 1.0) * 12.0 };
                    gal_dir(rng.f64() * 360.0, b)
                } else {
                    (DVec3::new((rng.f64() * 2.0 - 1.0) * 16000.0, (rng.f64() * 2.0 - 1.0) * 16000.0, 0.0) - cam).normalize()
                }
            })
            .collect();
        for m_lim in [6.5, 12.0] {
            let exact: Vec<[f64; 3]> = dirs.par_iter().map(|&d| g.unresolved_radiance_fast(cam, d, m_lim, false, table, 0.35, 4096, 0.5).0).collect();
            println!("  {name}, m_lim {m_lim}:");
            for (vname, groups) in &variants {
                let t = merged(groups);
                let approx: Vec<[f64; 3]> = dirs.par_iter().map(|&d| g.unresolved_radiance_fast(cam, d, m_lim, false, &t, 0.35, 4096, 0.5).0).collect();
                let mut ey: Vec<f64> = approx.iter().zip(&exact).map(|(a, e)| (lum_y(*a) / lum_y(*e) - 1.0).abs()).collect();
                ey.sort_by(|a, b| a.total_cmp(b));
                // erro de cor: maior desvio de um canal depois de igualar a luminância
                let ec = approx.iter().zip(&exact).map(|(a, e)| (0..3).map(|c| ((a[c] / lum_y(*a)) / (e[c] / lum_y(*e)) - 1.0).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
                println!("    {vname:<66} brilho: med {:.2}% p95 {:.2}% máx {:.2}% | cor (pior canal): {:.1}%", 100.0 * ey[ey.len() / 2], 100.0 * ey[ey.len() * 95 / 100], 100.0 * ey[ey.len() - 1], 100.0 * ec);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want = |s: &str| args.is_empty() || args.iter().any(|a| a == s);
    let t = Instant::now();
    let g = Galaxy::new(vec![], f64::NEG_INFINITY);
    let lut = build_color_lut(DEFAULT_WHITE_K);
    let table = g.faint_rgb_table(&lut);
    println!("Galaxy::new + faint_rgb_table: {:.1} ms; EXT_K_RGB = {:?}", t.elapsed().as_secs_f64() * 1e3, EXT_K_RGB);
    if want("table") {
        section_table(&g, &lut, &table);
    }
    if want("conserve") {
        section_conserve(&g, &lut, &table);
    }
    if args.iter().any(|a| a == "probe") {
        section_probe(&g, &lut, &table);
    }
    if let Some(i) = args.iter().position(|a| a == "galaxy") {
        let tag = args.get(i + 1).map(String::as_str).unwrap_or("now");
        section_galaxy(&g, &lut, &table, tag);
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "views") {
        let tag = args.get(i + 1).map(String::as_str).unwrap_or("now");
        section_views(&g, &table, tag);
        return;
    }
    if want("dust") {
        section_dust(&g, &lut, &table);
    }
    if want("sky") {
        section_sky(&g, &table);
    }
    if want("fast") {
        section_fast(&g, &table);
    }
    if want("groups") {
        section_groups(&g, &table);
    }
}
