//! Testes de integração do sv-galaxy. Rode em release:
//! cargo test --release -p sv-galaxy --target-dir target/agent-galaxy

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use glam::DVec3;
use rayon::prelude::*;
use sv_core::frame::SUN_POS;
use sv_core::octree::{band_bright_mag, band_level, NodeKey, ROOT_HALF};
use sv_core::photometry::{apparent_mag, distance_for_apparent_mag, lum_v_from_abs_mag};
use sv_core::{Star, StarKind};
use sv_galaxy::model::{self, N_POP};
use sv_galaxy::rng::Rng;
use sv_galaxy::{band_spatial_levels, sun_av, ChunkKey, Galaxy, GALAXY_MODEL_GLSL, MAX_SPATIAL_LEVEL, N_BANDS};

fn galaxy() -> &'static Galaxy {
    static G: OnceLock<Galaxy> = OnceLock::new();
    G.get_or_init(|| Galaxy::new(vec![], f64::NEG_INFINITY))
}

fn ck(band: usize, node: NodeKey) -> ChunkKey {
    ChunkKey { band: band as u8, node }
}

/// Regiões de teste: Sol, bojo, halo, braço, centro.
const POINTS: [DVec3; 5] = [SUN_POS, DVec3::new(150.0, -90.0, 60.0), DVec3::new(9000.0, 12000.0, 7000.0), DVec3::new(-3000.0, 5200.0, -15.0), DVec3::new(40.0, 10.0, 3.0)];

/// Nós contendo as regiões de teste, em todos os níveis até 18.
fn node_keys() -> Vec<NodeKey> {
    POINTS.iter().flat_map(|p| (0..18u8).map(move |l| NodeKey::containing(*p, l).unwrap())).collect()
}

/// Chunks de teste: todas as bandas × regiões × alguns níveis, sem os gigantes.
fn test_chunks() -> Vec<ChunkKey> {
    let g = galaxy();
    let mut v = Vec::new();
    for p in POINTS {
        for band in 0..N_BANDS {
            for level in [0u8, 3, 6, 9, 12, 15] {
                let key = ck(band, NodeKey::containing(p, level).unwrap());
                if g.expected_chunk_count(key) < 2.0e5 {
                    v.push(key);
                }
            }
        }
    }
    v
}

/// Chave de ordenação total de uma estrela (para comparar conjuntos).
fn star_key(s: &Star) -> (u64, u64, u64, u32, u32, u32) {
    (s.pos.x.to_bits(), s.pos.y.to_bits(), s.pos.z.to_bits(), s.lum_v.to_bits(), s.teff.to_bits(), s.catalog_index)
}

fn as_set(mut v: Vec<Star>) -> Vec<Star> {
    v.sort_by_key(star_key);
    v
}

fn stars_in_sphere(g: &Galaxy, center: DVec3, radius: f64) -> Vec<Star> {
    let level = ((2.0 * ROOT_HALF / radius).log2().ceil() as u8).min(20);
    let n = 1u64 << level;
    let s = 2.0 * ROOT_HALF / n as f64;
    let idx = |v: f64| (((v + ROOT_HALF) / s).floor().max(0.0) as u64).min(n - 1) as u32;
    let lo = [idx(center.x - radius), idx(center.y - radius), idx(center.z - radius)];
    let hi = [idx(center.x + radius), idx(center.y + radius), idx(center.z + radius)];
    let mut keys = Vec::new();
    for band in 0..N_BANDS {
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

fn spectral_class(s: &Star) -> usize {
    if s.kind == StarKind::WhiteDwarf {
        return 7;
    }
    match s.teff {
        t if t >= 30000.0 => 0,
        t if t >= 10000.0 => 1,
        t if t >= 7300.0 => 2,
        t if t >= 6000.0 => 3,
        t if t >= 5300.0 => 4,
        t if t >= 3900.0 => 5,
        _ => 6,
    }
}

// ------------------------------------------------------------------------------------ modelo

#[test]
fn local_density_and_population_mix() {
    let d = sv_galaxy::density(SUN_POS);
    let tot: f64 = d.iter().sum();
    assert!((tot - 0.100).abs() < 1e-9, "densidade local {tot}");
    assert!((d[model::POP_THICK] / tot - 0.10).abs() < 1e-9);
    assert!((d[model::POP_HALO] / tot - 0.005).abs() < 1e-9);
    assert!(d[model::POP_BULGE] / tot < 1e-6);
    assert_eq!(galaxy().density(SUN_POS), d);
    // densidade positiva e finita em todo o cubo raiz, inclusive no centro e nos cantos
    for p in [DVec3::ZERO, DVec3::splat(ROOT_HALF), DVec3::new(-ROOT_HALF, 0.0, 0.0), DVec3::new(0.0, 0.0, 5000.0)] {
        for v in sv_galaxy::density(p) {
            assert!(v.is_finite() && v >= 0.0, "{p:?}: {v}");
        }
        let a = sv_galaxy::dust_av_per_pc(p);
        assert!(a.is_finite() && a >= 0.0);
    }
}

#[test]
fn total_mass_and_counts() {
    let g = galaxy();
    let n = g.total_stars();
    let mass: f64 = (0..N_POP).map(|p| n[p] * g.population(p).mean_mass).sum();
    let stars: f64 = n.iter().sum();
    assert!((3.0e10..8.0e10).contains(&mass), "massa estelar {mass:e}");
    assert!((0.7e11..3.0e11).contains(&stars), "nº de estrelas {stars:e}");
}

#[test]
fn local_sphere_matches_recons() {
    let g = galaxy();
    let r = 25.0;
    let stars = stars_in_sphere(g, SUN_POS, r);
    let vol = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
    let dens = stars.len() as f64 / vol;
    // 0.1/pc³ → ~6545 estrelas; tolerância de 4σ de Poisson
    let sigma = (0.1 * vol).sqrt() / vol;
    assert!((dens - 0.1).abs() < 4.0 * sigma + 0.002, "densidade gerada {dens}");
    let mut c = [0.0f64; 8];
    for s in &stars {
        if !matches!(s.kind, StarKind::Giant | StarKind::Supergiant) {
            c[spectral_class(s)] += 100.0 / stars.len() as f64;
        }
    }
    // RECONS: M ~75%, K ~12%, G ~7%, F ~3%, A ~0.6%, anãs brancas ~5–6%
    assert!((69.0..80.0).contains(&c[6]), "M {:.1}%", c[6]);
    assert!((8.5..15.0).contains(&c[5]), "K {:.1}%", c[5]);
    assert!((3.5..9.0).contains(&c[4]), "G {:.1}%", c[4]);
    assert!((1.5..4.5).contains(&c[3]), "F {:.1}%", c[3]);
    assert!((0.1..1.2).contains(&c[2]), "A {:.2}%", c[2]);
    assert!((4.0..8.0).contains(&c[7]), "WD {:.1}%", c[7]);
}

#[test]
fn local_luminosity_function_peaks_near_12() {
    let g = galaxy();
    let d = g.density(SUN_POS);
    let mut lf = [0.0f64; 32]; // M_V de −6 a 26, 1 mag
    for p in 0..N_POP {
        let t = g.population(p);
        for (l, b) in t.bands.iter().enumerate() {
            // a função quantil tem NQ intervalos de mesma probabilidade
            let nq = b.q.len().saturating_sub(1);
            for i in 0..nq {
                let lum = 0.5 * (b.q[i] as f64 + b.q[i + 1] as f64);
                let mv = 4.83 - 2.5 * lum.log10();
                let bin = (mv + 6.0).floor();
                if bin >= 0.0 && (bin as usize) < lf.len() {
                    lf[bin as usize] += d[p] * t.frac[l] / nq as f64;
                }
            }
        }
    }
    let peak = (0..32).max_by(|a, b| lf[*a].total_cmp(&lf[*b])).unwrap() as f64 - 6.0;
    assert!((11.0..=13.0).contains(&peak), "pico da LF em M_V {peak}..{}", peak + 1.0);
    // valores clássicos (Reid & Gizis / Wielen), estrelas/pc³/mag
    let at = |mv: f64| lf[(mv + 6.0) as usize];
    assert!((0.007..0.018).contains(&at(12.0)), "Φ(12) = {}", at(12.0));
    assert!((0.0025..0.006).contains(&at(5.0)), "Φ(5) = {}", at(5.0));
    assert!((0.00002..0.0003).contains(&at(1.0)), "Φ(1) = {}", at(1.0));
    let sum: f64 = lf.iter().sum();
    assert!((sum - 0.1).abs() < 0.002, "Σ LF = {sum}");
}

#[test]
fn bright_star_counts_from_sun() {
    let g = galaxy();
    let sel = g.select_chunks(SUN_POS, 7.0, f64::INFINITY, 3.0);
    let mags: Vec<f32> = sel
        .chunks
        .par_iter()
        .flat_map_iter(|k| g.generate_chunk(*k).into_iter().map(|s| apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS)) as f32).filter(|m| *m < 7.0))
        .collect();
    // céu real (Hipparcos/Tycho): ~5 000 até V=6, ~9 000 até 6.5, ~15 000 até 7
    for (v, real) in [(6.0f32, 5000.0), (6.5, 9000.0), (7.0, 15000.0)] {
        let n = mags.iter().filter(|m| **m < v).count() as f64;
        assert!((n / real - 1.0).abs() < 0.30, "V < {v}: {n} (real {real})");
    }
}

#[test]
fn faint_light_table() {
    let g = galaxy();
    for p in 0..N_POP {
        let t = g.faint_lum_table(p);
        assert_eq!(t.len(), sv_galaxy::FAINT_LUM_N);
        assert!(t.windows(2).all(|w| w[0] >= w[1]), "tabela não monotônica");
        let mean = g.population(p).mean_lum_v;
        assert!((t[0] as f64 / mean - 1.0).abs() < 1e-3, "pop {p}: {} vs {mean}", t[0]);
        assert!((*t.last().unwrap() as f64) < 1e-6 * mean);
        assert!(g.mean_lum_fainter_than(p, 6.5) < mean && g.mean_lum_fainter_than(p, 6.5) > 0.0);
        assert_eq!(g.mean_lum_fainter_than(p, -30.0), t[0] as f64);
    }
}

// ------------------------------------------------------------------------------------ geração

/// O conjunto de estrelas de uma região é o mesmo em qualquer nível: filhos, netos, e pedidos
/// mais fundos que a folha.
#[test]
fn cross_level_consistency() {
    let g = galaxy();
    let mut checked = 0usize;
    let mut deep_checked = 0usize;
    for p in POINTS {
        for band in 0..N_BANDS {
            for level in [0u8, 2, 5, 8, 10, 12, 14] {
                let node = NodeKey::containing(p, level).unwrap();
                let key = ck(band, node);
                if g.expected_chunk_count(key) > 1.5e5 {
                    continue;
                }
                let parent = g.generate_chunk(key);
                assert_eq!(g.chunk_count(key), parent.len() as u64, "{key:?}");
                let children = node.children();
                let kids: Vec<Star> = children.iter().flat_map(|c| g.generate_chunk(ck(band, *c))).collect();
                let kid_count: u64 = children.iter().map(|c| g.chunk_count(ck(band, *c))).sum();
                assert_eq!(kid_count, parent.len() as u64, "{key:?}: contagens dos filhos");
                let grandkids: Vec<Star> = children.iter().flat_map(|c| c.children()).flat_map(|c| g.generate_chunk(ck(band, c))).collect();
                let set = as_set(parent.clone());
                assert!(as_set(kids) == set, "{key:?}: união dos 8 filhos ≠ pai");
                assert!(as_set(grandkids) == set, "{key:?}: união dos 64 netos ≠ pai");
                checked += parent.len();
                // pedidos bem mais fundos (em geral abaixo da folha): subconjunto exato
                for (i, s) in parent.iter().enumerate().step_by((parent.len() / 6).max(1)) {
                    for dl in [3u8, 7, MAX_SPATIAL_LEVEL - level] {
                        let l = (level + dl).min(MAX_SPATIAL_LEVEL);
                        let deep = NodeKey::containing(s.pos, l).unwrap();
                        let expect: Vec<Star> = parent.iter().filter(|x| NodeKey::containing(x.pos, l) == Some(deep)).copied().collect();
                        assert!(!expect.is_empty());
                        let got = g.generate_chunk(ck(band, deep));
                        assert!(as_set(got.clone()) == as_set(expect), "{key:?}: pedido fundo {deep:?} (estrela {i})");
                        assert_eq!(g.chunk_count(ck(band, deep)), got.len() as u64);
                        assert!(got.windows(2).all(|w| w[0].lum_v >= w[1].lum_v));
                        deep_checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 500_000 && deep_checked > 2000, "{checked} {deep_checked}");
    // chaves inválidas não geram nada
    assert!(g.generate_chunk(ck(N_BANDS, NodeKey::ROOT)).is_empty());
    assert!(g.generate_chunk(ck(3, NodeKey { level: 2, x: 4, y: 0, z: 0 })).is_empty());
    assert_eq!(g.chunk_count(ck(3, NodeKey { level: MAX_SPATIAL_LEVEL + 1, x: 0, y: 0, z: 0 })), 0);
}

#[test]
fn deterministic_across_calls_order_and_threads() {
    let g = galaxy();
    let keys = test_chunks();
    let reference: Vec<Vec<Star>> = keys.iter().map(|k| g.generate_chunk(*k)).collect();
    assert!(reference.iter().map(|v| v.len()).sum::<usize>() > 300_000);
    // mesma chave de novo, em ordem inversa
    for (k, r) in keys.iter().zip(&reference).rev() {
        assert_eq!(&g.generate_chunk(*k), r, "{k:?}");
    }
    // em threads do sistema (cache de repartições vazio em cada um)
    std::thread::scope(|s| {
        for t in 0..4 {
            let (keys, reference) = (&keys, &reference);
            s.spawn(move || {
                for (i, k) in keys.iter().enumerate().skip(t).step_by(3) {
                    assert_eq!(&g.generate_chunk(*k), &reference[i], "{k:?}");
                }
            });
        }
    });
    // no pool do rayon
    let par: Vec<Vec<Star>> = keys.par_iter().map(|k| g.generate_chunk(*k)).collect();
    assert!(par == reference);
    // outra instância da galáxia (tabelas reconstruídas) dá o mesmo resultado
    let g2 = Galaxy::new(vec![], f64::NEG_INFINITY);
    for (k, r) in keys.iter().zip(&reference).step_by(5) {
        assert_eq!(&g2.generate_chunk(*k), r, "{k:?}");
    }
}

#[test]
fn stars_inside_box_in_band_and_sorted() {
    let g = galaxy();
    let mut total = 0usize;
    for key in test_chunks() {
        let stars = g.generate_chunk(key);
        assert_eq!(stars.len() as u64, g.chunk_count(key), "{key:?}");
        assert!(g.expected_chunk_count(key).is_finite());
        for (i, s) in stars.iter().enumerate() {
            assert_eq!(NodeKey::containing(s.pos, key.node.level), Some(key.node), "{key:?}: {:?} fora da caixa", s.pos);
            assert_eq!(band_level(s.abs_mag()), key.band, "{key:?}: M_V {} fora da banda", s.abs_mag());
            assert_eq!(s.catalog_index, Star::PROCEDURAL);
            assert!(s.lum_v > 0.0 && s.teff > 1000.0 && s.teff < 250_000.0 && s.radius_rsun > 0.0, "{s:?}");
            if i > 0 {
                assert!(stars[i - 1].lum_v >= s.lum_v, "{key:?}: fora de ordem em {i}");
            }
        }
        total += stars.len();
    }
    assert!(total > 300_000);
}

/// Contagens por nó coerentes com λ em várias escalas (dispersão de Poisson, teste frouxo).
#[test]
fn counts_follow_poisson_at_all_scales() {
    let g = galaxy();
    let mut tests = 0;
    for (pi, p) in POINTS.iter().enumerate() {
        for level in [2u8, 4, 6, 8, 10, 12, 14, 16] {
            for band in [3usize, 5, 7, 9, 11, 13, 15, 17] {
                let base = NodeKey::containing(*p, level).unwrap();
                let n = 1u32 << level;
                let side = n.min(8);
                let o = |v: u32| v.saturating_sub(side / 2).min(n - side);
                let (x0, y0, z0) = (o(base.x), o(base.y), o(base.z));
                let (mut chi2, mut var, mut dof, mut sum_c, mut sum_l) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for i in 0..side * side * side {
                    let node = NodeKey { level, x: x0 + i % side, y: y0 + (i / side) % side, z: z0 + i / (side * side) };
                    let lam = g.expected_chunk_count(ck(band, node));
                    if !(0.05..2.0e5).contains(&lam) {
                        continue;
                    }
                    let c = g.chunk_count(ck(band, node)) as f64;
                    chi2 += (c - lam) * (c - lam) / lam;
                    var += 2.0 + 1.0 / lam;
                    dof += 1.0;
                    sum_c += c;
                    sum_l += lam;
                }
                if dof < 20.0 {
                    continue;
                }
                // o halo usa quadratura por nó: tolera 2% de viés sistemático em λ
                let bias = 0.02 * sum_l;
                assert!((sum_c - sum_l).abs() < 5.0 * sum_l.sqrt() + bias + 2.0, "região {pi} nível {level} banda {band}: Σc = {sum_c}, Σλ = {sum_l}");
                assert!((chi2 - dof).abs() < 6.0 * var.sqrt() + 0.02 * 0.02 * sum_l + 0.1 * dof, "região {pi} nível {level} banda {band}: χ² = {chi2:.1} para {dof} nós");
                tests += 1;
            }
        }
    }
    assert!(tests > 100, "{tests}");
}

#[test]
fn node_integrals_are_consistent() {
    let grid = sv_galaxy::grid::Grid::new(*model::model());
    // filhos somam o pai (exato para discos e bojo, a menos do arredondamento das tabelas de
    // soma acumulada, ~1e-6 estrela; o halo usa quadratura nos nós suaves)
    for key in node_keys() {
        let parent = grid.node_integrals(key);
        let mut sum = [0.0; N_POP];
        for c in key.children() {
            let v = grid.node_integrals(c);
            for p in 0..N_POP {
                sum[p] += v[p];
            }
        }
        for p in 0..N_POP {
            let tol = if p == model::POP_HALO { 2e-2 } else { 1e-9 };
            assert!((sum[p] - parent[p]).abs() <= tol * parent[p].abs() + 1e-5, "{key:?} pop {p}: {} vs {}", sum[p], parent[p]);
        }
    }
    // integral da malha × integral de Monte Carlo da forma fechada
    let mut rng = Rng::new(7);
    for key in [NodeKey::containing(SUN_POS, 6).unwrap(), NodeKey::containing(SUN_POS, 4).unwrap(), NodeKey::containing(DVec3::new(300.0, 200.0, 100.0), 6).unwrap(), NodeKey::ROOT] {
        let (min, size) = (key.box_min(), 2.0 * key.half_size());
        // amostragem estratificada em z (o disco é muito mais fino que os nós do topo)
        let n = 2_000_000;
        let mut mc = [0.0; N_POP];
        for _ in 0..n {
            let u = rng.f64();
            // z ~ densidade ∝ mistura de uniforme e dupla exponencial de 200 pc em torno do plano
            let z = if rng.f64() < 0.5 { min.z + u * size } else { -200.0 * rng.f64().ln() * if u < 0.5 { 1.0 } else { -1.0 } };
            if z < min.z || z >= min.z + size {
                continue;
            }
            let pdf = 0.5 / size + 0.5 * (-z.abs() / 200.0).exp() / 400.0;
            let p = DVec3::new(min.x + rng.f64() * size, min.y + rng.f64() * size, z);
            let d = model::density(p);
            for i in 0..N_POP {
                mc[i] += d[i] / pdf;
            }
        }
        let integ = grid.node_integrals(key);
        for i in 0..N_POP {
            let est = mc[i] * size * size / n as f64;
            // o bojo é pequeno demais para o Monte Carlo uniforme em xy do cubo raiz: confere a
            // normalização analítica
            if key.level == 0 && i == model::POP_BULGE {
                assert!((integ[i] / model::BULGE_N_STARS - 1.0).abs() < 0.01, "bojo: {:e}", integ[i]);
                continue;
            }
            // populações desprezíveis no nó (cauda do bojo a 8 kpc, p.ex.) não contam
            if integ[i].max(est) < 1.0e-4 * integ.iter().sum::<f64>() {
                continue;
            }
            assert!((integ[i] / est - 1.0).abs() < 0.04, "{key:?} pop {i}: malha {:e} × MC {:e}", integ[i], est);
        }
    }
}

#[test]
fn positions_follow_density() {
    // Num nó grande (nível 5, 2048 pc) que contém o Sol, a distribuição vertical das estrelas do
    // nível 5 deve seguir a mistura de exponenciais do modelo, e o braço deve aparecer em xy.
    let g = galaxy();
    let key = NodeKey::containing(SUN_POS, 5).unwrap();
    let stars = g.generate_chunk(ck(5, key));
    assert!(stars.len() > 20_000, "{}", stars.len());
    let frac_within = |h: f64| stars.iter().filter(|s| s.pos.z.abs() < h).count() as f64 / stars.len() as f64;
    // esperado pela densidade em forma fechada × frações da banda (Monte Carlo)
    let (min, size) = (key.box_min(), 2.0 * key.half_size());
    let mut rng = Rng::new(3);
    let fr: Vec<f64> = (0..N_POP).map(|p| g.population(p).frac[5]).collect();
    let (mut w100, mut w300, mut wall) = (0.0, 0.0, 0.0);
    for _ in 0..3_000_000 {
        // amostra z por importância numa faixa de ±1500 pc (o resto é desprezível para o teste)
        let z = (rng.f64() * 2.0 - 1.0) * 1500.0;
        if z < min.z || z >= min.z + size {
            continue;
        }
        let p = DVec3::new(min.x + rng.f64() * size, min.y + rng.f64() * size, z);
        let d = model::density(p);
        let w: f64 = (0..N_POP).map(|i| d[i] * fr[i]).sum();
        wall += w;
        if z.abs() < 100.0 {
            w100 += w;
        }
        if z.abs() < 300.0 {
            w300 += w;
        }
    }
    let in_slab = stars.iter().filter(|s| s.pos.z.abs() < 1500.0).count() as f64 / stars.len() as f64;
    assert!(in_slab > 0.97);
    assert!((frac_within(100.0) / in_slab - w100 / wall).abs() < 0.02, "|z|<100: {} × {}", frac_within(100.0), w100 / wall);
    assert!((frac_within(300.0) / in_slab - w300 / wall).abs() < 0.02, "|z|<300: {} × {}", frac_within(300.0), w300 / wall);
}

// ------------------------------------------------------------------------------------ catálogo

fn cat_star(pos: DVec3, m_v: f64, index: u32) -> Star {
    Star { pos, lum_v: lum_v_from_abs_mag(m_v) as f32, teff: 5772.0, radius_rsun: 1.0, kind: StarKind::MainSequence, catalog_index: index }
}

#[test]
fn catalog_is_indexed_merged_and_filters_procedurals() {
    let far = DVec3::new(30000.0, 30000.0, 30000.0); // canto do halo: densidade desprezível
    let mut catalog = vec![
        cat_star(SUN_POS, 4.83, 0),
        cat_star(SUN_POS + DVec3::new(1.3, 0.2, -0.4), 4.38, 1),
        cat_star(SUN_POS + DVec3::new(-2.0, 1.0, 1.0), 1.45, 2),
        cat_star(SUN_POS + DVec3::new(60.0, -40.0, 30.0), -5.5, 3),
        cat_star(far, 10.0, 4),
        cat_star(far + DVec3::new(0.01, 0.0, 0.0), 10.2, 5),
        cat_star(SUN_POS + DVec3::new(1.0e-5, 0.0, 0.0), 4.9, 6),
    ];
    // uma estrela fora do cubo raiz é ignorada sem pânico
    catalog.push(cat_star(DVec3::splat(1.0e6), 5.0, 7));
    let m_complete = 6.5;
    let g = Galaxy::new(catalog.clone(), m_complete);
    let plain = galaxy();
    assert_eq!(g.catalog_len(), 8);
    assert_eq!(g.m_complete(), m_complete);

    for s in &catalog[..7] {
        let band = band_level(s.abs_mag()) as usize;
        for level in [10u8, 14, 20, 21, 22, MAX_SPATIAL_LEVEL] {
            let key = ck(band, NodeKey::containing(s.pos, level).unwrap());
            let stars = g.generate_chunk(key);
            assert_eq!(stars.iter().filter(|x| x.catalog_index == s.catalog_index).count(), 1, "estrela {} ausente em {key:?}", s.catalog_index);
            assert!(stars.iter().any(|x| x == s));
            assert!(stars.windows(2).all(|w| w[0].lum_v >= w[1].lum_v));
            assert_eq!(g.chunk_count(key), plain.chunk_count(key) + stars.iter().filter(|x| x.catalog_index != Star::PROCEDURAL).count() as u64);
            // e não aparece nas outras bandas
            assert!(g.generate_chunk(ck((band + 1) % N_BANDS, key.node)).iter().all(|x| x.catalog_index != s.catalog_index));
        }
    }
    // união dos filhos == pai também com catálogo
    let node = NodeKey::containing(SUN_POS, 10).unwrap();
    for band in 0..N_BANDS {
        let parent = as_set(g.generate_chunk(ck(band, node)));
        let kids = as_set(node.children().iter().flat_map(|c| g.generate_chunk(ck(band, *c))).collect());
        assert!(parent == kids, "banda {band}");
    }

    // Filtro: nenhuma procedural com magnitude OBSERVADA (com a poeira) mais brilhante que
    // m_complete vista do Sol; as demais são exatamente as mesmas da galáxia sem catálogo (as
    // estrelas deste catálogo sintético são todas mais brilhantes que m_complete ou invisíveis do
    // Sol, então a completeza além de m_complete é nula e não há afinamento).
    assert!(g.sun_filter().unwrap().completeness(m_complete + 1.0, 30.0) == 0.0);
    let sel = g.select_chunks(SUN_POS, 8.0, f64::INFINITY, 3.0);
    let (mut kept, mut bright) = (0usize, 0usize);
    for key in &sel.chunks {
        let with: Vec<Star> = g.generate_chunk(*key).into_iter().filter(|s| s.catalog_index == Star::PROCEDURAL).collect();
        let all = plain.generate_chunk(*key);
        let mag = |s: &Star| apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS)) + sun_av(s.pos);
        bright += all.iter().filter(|s| mag(s) < m_complete).count();
        for s in &with {
            assert!(mag(s) >= m_complete - 1e-4, "procedural com V = {} < m_complete", mag(s));
        }
        // a fronteira do filtro é avaliada por expressões diferentes dos dois lados: tolera
        // divergência só em estrelas a menos de 1e-4 mag do limite
        let near = |s: &Star| (mag(s) - m_complete).abs() < 1e-4;
        let a: Vec<&Star> = with.iter().filter(|s| !near(s)).collect();
        let b: Vec<&Star> = all.iter().filter(|s| mag(s) >= m_complete && !near(s)).collect();
        assert!(a == b, "{key:?}: filtro alterou outras estrelas");
        kept += with.len();
    }
    assert!(kept > 20_000 && bright > 5000, "{kept} {bright}");

    // Seleção: o chunk de catálogo numa região vazia é listado.
    let band = band_level(10.0) as usize;
    let cam = far - DVec3::splat(2.0);
    let sel = g.select_chunks(cam, 12.0, f64::INFINITY, 3.0);
    let key_far = ck(band, NodeKey::containing(far, sel.band_levels[band]).unwrap());
    assert!(sel.chunks.contains(&key_far), "chunk de catálogo ausente");
    let n_cat: usize = sel.chunks.iter().map(|k| g.generate_chunk(*k).iter().filter(|s| s.catalog_index != Star::PROCEDURAL).count()).sum();
    assert_eq!(n_cat, 3, "as 2 estrelas do canto + a supergigante vizinha do Sol, visível de lá");
    // e a galáxia sem catálogo só lista chunks com estrelas
    let sel0 = plain.select_chunks(cam, 12.0, f64::INFINITY, 3.0);
    assert!(sel0.chunks.iter().all(|k| !plain.generate_chunk(*k).is_empty()));
    assert!(!sel0.chunks.contains(&key_far));
}

// ------------------------------------------------------------------------------------ seleção

const BULGE_CAM: DVec3 = DVec3::new(300.0, -200.0, 150.0);

#[test]
fn selection_criterion_and_completeness() {
    let g = galaxy();
    for (camera, m_lim, cpr) in [(SUN_POS, 6.5, 3.0), (SUN_POS, 10.0, 3.0), (SUN_POS, 13.0, 2.0), (BULGE_CAM, 6.5, 3.0), (BULGE_CAM, 10.0, 4.0), (DVec3::new(0.0, 0.0, 20000.0), 8.0, 3.0)] {
        let sel = g.select_chunks(camera, m_lim, f64::INFINITY, cpr);
        assert_eq!(sel.m_lim_eff, m_lim);
        assert_eq!(sel.band_levels, band_spatial_levels(m_lim, cpr));
        let set: HashSet<ChunkKey> = sel.chunks.iter().copied().collect();
        assert_eq!(set.len(), sel.chunks.len(), "chunks repetidos");
        assert!(sel.chunks.windows(2).all(|w| w[0] < w[1]), "fora de ordem");
        assert!((sel.chunks.len() as f64) < N_BANDS as f64 * 4.2 * (2.0 * cpr + 1.8f64).powi(3), "{} chunks (câmera {camera:?}, m_lim {m_lim})", sel.chunks.len());
        let mut total = 0u64;
        for k in &sel.chunks {
            let b = k.band as usize;
            let d = distance_for_apparent_mag(band_bright_mag(k.band), m_lim);
            assert_eq!(k.node.level, sel.band_levels[b]);
            assert!(k.node.distance_to(camera) < d * (1.0 + 1e-9), "{k:?} fora do alcance");
            assert!(2.0 * k.node.half_size() <= d / cpr || k.node.level == MAX_SPATIAL_LEVEL, "{k:?}: chunk grande demais");
            assert!(k.node.level == 0 || 4.0 * k.node.half_size() > d / cpr, "{k:?}: chunk pequeno demais");
            let c = g.chunk_count(*k);
            assert!(c > 0, "{k:?} listado vazio");
            total += c;
        }
        assert_eq!(total as f64, sel.expected_stars);
        // força bruta: todo nó do nível da banda dentro do alcance e com estrelas está na seleção
        for band in 0..N_BANDS {
            let level = sel.band_levels[band];
            let d = distance_for_apparent_mag(band_bright_mag(band as u8), m_lim);
            let n = 1u64 << level;
            let s = 2.0 * ROOT_HALF / n as f64;
            let idx = |v: f64| (((v + ROOT_HALF) / s).floor().clamp(0.0, (n - 1) as f64)) as u32;
            let (lo, hi) = (camera - DVec3::splat(d), camera + DVec3::splat(d));
            for x in idx(lo.x)..=idx(hi.x) {
                for y in idx(lo.y)..=idx(hi.y) {
                    for z in idx(lo.z)..=idx(hi.z) {
                        let k = ck(band, NodeKey { level, x, y, z });
                        if k.node.distance_to(camera) < d * (1.0 - 1e-9) && g.chunk_count(k) > 0 {
                            assert!(set.contains(&k), "{k:?} faltando (câmera {camera:?}, m_lim {m_lim})");
                        }
                    }
                }
            }
        }
        // o que é gerado bate com a contagem
        let generated: usize = sel.chunks.par_iter().map(|k| g.generate_chunk(*k).len()).sum();
        assert_eq!(generated as f64, sel.expected_stars);
    }
    // os níveis das bandas não dependem da câmera
    assert_eq!(g.select_chunks(SUN_POS, 9.0, f64::INFINITY, 3.0).band_levels, g.select_chunks(BULGE_CAM, 9.0, f64::INFINITY, 3.0).band_levels);
}

#[test]
fn selection_loads_what_is_visible() {
    // No bojo com m_lim 6.5 a seleção fica na ordem do que é realmente visível.
    let g = galaxy();
    for camera in [SUN_POS, BULGE_CAM] {
        let sel = g.select_chunks(camera, 6.5, f64::INFINITY, 3.0);
        let visible: usize = sel.chunks.par_iter().map(|k| g.generate_chunk(*k).iter().filter(|s| apparent_mag(s.abs_mag(), s.pos.distance(camera)) < 6.5).count()).sum();
        assert!(visible > 1000);
        assert!(sel.expected_stars < 40.0 * visible as f64, "{} selecionadas para {visible} visíveis", sel.expected_stars);
        // nenhuma estrela visível fica de fora: compara com uma esfera gerada em outro nível
        let r = 60.0;
        let near = stars_in_sphere(g, camera, r);
        let vis_near = near.iter().filter(|s| apparent_mag(s.abs_mag(), s.pos.distance(camera)) < 6.5).count();
        let sel_near: usize = sel.chunks.par_iter().map(|k| g.generate_chunk(*k).iter().filter(|s| s.pos.distance(camera) < r && apparent_mag(s.abs_mag(), s.pos.distance(camera)) < 6.5).count()).sum();
        assert_eq!(vis_near, sel_near);
    }
}

#[test]
fn selection_budget_reduces_m_lim() {
    let g = galaxy();
    for camera in [SUN_POS, BULGE_CAM] {
        let full = g.select_chunks(camera, 14.0, f64::INFINITY, 3.0);
        let budget = full.expected_stars / 20.0;
        let sel = g.select_chunks(camera, 14.0, budget, 3.0);
        assert!(sel.m_lim_eff < 14.0 && sel.m_lim_eff.is_finite());
        assert!(sel.expected_stars <= budget, "{} > {budget}", sel.expected_stars);
        assert!(!sel.chunks.is_empty());
        // é exatamente a seleção de m_lim_eff
        let direct = g.select_chunks(camera, sel.m_lim_eff, f64::INFINITY, 3.0);
        assert_eq!(direct.chunks, sel.chunks);
        assert_eq!(direct.band_levels, sel.band_levels);
        // aproveita o orçamento: 0.02 mag a mais já estoura
        let more = g.select_chunks(camera, sel.m_lim_eff + 0.02, f64::INFINITY, 3.0);
        assert!(sel.expected_stars >= 0.97 * budget || more.expected_stars > budget, "orçamento subutilizado: {} de {budget}", sel.expected_stars);
        // orçamento folgado não muda nada
        assert_eq!(g.select_chunks(camera, 9.0, 1e18, 3.0).m_lim_eff, 9.0);
    }
}

// ------------------------------------------------------------------------------------ poeira

#[test]
fn dust_normalisation_and_integral() {
    let m = model::model();
    let plane = DVec3::new(SUN_POS.x, SUN_POS.y, 0.0);
    // DUST_AV_SUN é a média azimutal no plano em R0 (o fator dos braços tem média 1 no anel, a
    // menos da interpolação linear da tabela S̄(R))
    let nphi = 4096;
    let ring: f64 = (0..nphi)
        .map(|j| {
            let phi = (j as f64 + 0.5) / nphi as f64 * std::f64::consts::TAU;
            m.dust_plane(model::R0 * phi.cos(), model::R0 * phi.sin()).0
        })
        .sum::<f64>()
        / nphi as f64;
    assert!((ring / model::DUST_AV_SUN - 1.0).abs() < 0.01, "média no anel do Sol {ring:e}");
    // o Sol fica num interbraço: menos poeira que a média, mas não muito
    let sun = m.dust_plane(plane.x, plane.y).0;
    assert!((0.8..1.0).contains(&(sun / model::DUST_AV_SUN)), "poeira no Sol {sun:e}");
    // as nuvens próximas (a ≥ 140 pc, σ de profundidade ≤ 100 pc) quase não chegam ao Sol
    assert!((m.dust_smooth(plane) / sun - 1.0).abs() < 1e-6);
    // o fator de ruído tem média 1
    let mut rng = Rng::new(99);
    let n = 300_000;
    let mut s = 0.0;
    for _ in 0..n {
        let p = DVec3::new(rng.f64() * 30000.0 - 15000.0, rng.f64() * 30000.0 - 15000.0, rng.f64() * 600.0 - 300.0);
        s += (model::DUST_NOISE_S * model::dust_noise(p)).exp() / model::DUST_NOISE_NORM;
    }
    assert!((s / n as f64 - 1.0).abs() < 0.02, "média do ruído {}", s / n as f64);
    // integral: zero, simetria, aditividade, ordem de grandeza
    assert_eq!(sv_galaxy::extinction_av(SUN_POS, SUN_POS), 0.0);
    let a = SUN_POS;
    let c = SUN_POS + DVec3::new(900.0, 1300.0, 40.0);
    let b = (a + c) * 0.5;
    let (ab, bc, ac, ca) = (sv_galaxy::extinction_av(a, b), sv_galaxy::extinction_av(b, c), sv_galaxy::extinction_av(a, c), sv_galaxy::extinction_av(c, a));
    assert!((ac - ca).abs() < 1e-9 * ac);
    assert!(((ab + bc) / ac - 1.0).abs() < 0.01, "{ab} + {bc} × {ac}");
    assert!((0.5..5.0).contains(&ac), "A_V em 1.6 kpc no plano = {ac}");
    let gc = sv_galaxy::extinction_av(SUN_POS, DVec3::ZERO);
    assert!((10.0..45.0).contains(&gc), "A_V até o centro = {gc}");
    let pole = sv_galaxy::extinction_av(SUN_POS, SUN_POS + DVec3::new(0.0, 0.0, 5000.0));
    assert!((0.03..0.3).contains(&pole), "A_V até o polo = {pole}");
    // Simpson convergiu: compara com passo 4× menor feito à mão
    let fine: f64 = {
        let n = 4000;
        (0..n).map(|i| model::dust_av_per_pc(a + (c - a) * ((i as f64 + 0.5) / n as f64))).sum::<f64>() * (c - a).length() / n as f64
    };
    assert!((ac / fine - 1.0).abs() < 0.01, "{ac} × {fine}");
}

// ------------------------------------------------------------------------------------ GLSL

/// `const float GM_NOME = valor;` do espelho GLSL, e as tabelas de nível superior
/// `const float GM_NOME[N] = float[N](a, b, …);` (→ GM_NOME_i) e
/// `const vec4 GM_NOME[N] = vec4[N](vec4(a, b, c, d), …);` (→ GM_NOME_i_k).
fn glsl_constants() -> HashMap<String, f64> {
    let mut map = HashMap::new();
    for line in GALAXY_MODEL_GLSL.lines() {
        let (rest, width) = match (line.strip_prefix("const float "), line.strip_prefix("const vec4 ")) {
            (Some(r), _) => (r, 1),
            (_, Some(r)) => (r, 4),
            _ => continue,
        };
        let (name, value) = rest.split_once('=').expect("constante sem valor");
        let value = value.trim().trim_end_matches(';').trim();
        let parse = |v: &str| v.trim().parse::<f64>().unwrap_or_else(|_| panic!("valor inválido «{v}»: {line}"));
        match name.split_once('[') {
            None => {
                assert_eq!(width, 1, "vec4 escalar não suportado: {line}");
                map.insert(name.trim().to_string(), parse(value));
            }
            Some((base, _)) => {
                let inner = &value[value.find('(').expect("tabela sem parênteses") + 1..value.len() - 1];
                let nums: Vec<f64> = inner.replace("vec4(", "").replace(')', "").split(',').map(parse).collect();
                for (i, v) in nums.iter().enumerate() {
                    let key = if width == 1 { format!("{}_{i}", base.trim()) } else { format!("{}_{}_{}", base.trim(), i / 4, i % 4) };
                    map.insert(key, *v);
                }
            }
        }
    }
    map
}

fn rust_constants() -> Vec<(String, f64)> {
    use model::*;
    let m = model::model();
    let mut v: Vec<(String, f64)> = vec![
        ("GM_R0".into(), R0),
        ("GM_THIN_RD".into(), THIN_RD),
        ("GM_THICK_RD".into(), THICK_RD),
        ("GM_R_HOLE".into(), R_HOLE),
        ("GM_ARM_MEAN_DR".into(), ARM_MEAN_DR),
        ("GM_ARM_WIDTH_VAR".into(), ARM_WIDTH_VAR),
        ("GM_FEATHER_K".into(), FEATHER_K),
        ("GM_FEATHER_DT".into(), FEATHER_DT),
        ("GM_FEATHER_AMP".into(), FEATHER_AMP),
        ("GM_FEATHER_REACH".into(), FEATHER_REACH),
        ("GM_DUST_LANE_OFS".into(), DUST_LANE_OFS),
        ("GM_DUST_LANE_W".into(), DUST_LANE_W),
        ("GM_LONG_BAR_INV_MEAN".into(), LONG_BAR_INV_MEAN),
        ("GM_BULGE_X0".into(), BULGE_X0),        ("GM_BULGE_Y0".into(), BULGE_Y0),
        ("GM_BULGE_Z0".into(), BULGE_Z0),
        ("GM_BAR_COS".into(), BAR_COS),
        ("GM_BAR_SIN".into(), BAR_SIN),
        ("GM_HALO_Q".into(), HALO_Q),
        ("GM_HALO_RC".into(), HALO_RC),
        ("GM_DUST_RD".into(), DUST_RD),
        ("GM_DUST_HZ".into(), DUST_HZ),
        ("GM_DUST_R_FLARE".into(), DUST_R_FLARE),
        ("GM_DUST_NUC_AV".into(), DUST_NUC_AV),
        ("GM_DUST_NUC_R".into(), DUST_NUC_R),
        ("GM_DUST_HOLE".into(), DUST_HOLE),
        ("GM_DUST_R_HOLE".into(), DUST_R_HOLE),
        ("GM_DUST_ARM_AMP".into(), DUST_ARM_AMP),
        ("GM_DUST_NOISE_SCALE".into(), DUST_NOISE_SCALE),
        ("GM_DUST_NOISE_ZSTRETCH".into(), DUST_NOISE_ZSTRETCH),
        ("GM_DUST_NOISE_LACUN".into(), DUST_NOISE_LACUN),
        ("GM_DUST_NOISE_GAIN".into(), DUST_NOISE_GAIN),
        ("GM_DUST_NOISE_VAL".into(), DUST_NOISE_VAL),
        ("GM_DUST_NOISE_WIND".into(), DUST_NOISE_WIND),
        ("GM_DUST_NOISE_WIND_R".into(), DUST_NOISE_WIND_R),
        ("GM_DUST_NOISE_AMP".into(), DUST_NOISE_AMP),
        ("GM_DUST_NOISE_S".into(), DUST_NOISE_S),
        ("GM_DUST_NOISE_NORM".into(), DUST_NOISE_NORM),
        ("GM_N_BULGE".into(), m.n_bulge),
        ("GM_N_HALO".into(), m.n_halo),
        ("GM_DUST_A0".into(), m.dust_a0),
        ("GM_PI".into(), std::f64::consts::PI),
        ("GM_EXT_K_R".into(), sv_galaxy::EXT_K_RGB[0]),
        ("GM_EXT_K_G".into(), sv_galaxy::EXT_K_RGB[1]),
        ("GM_EXT_K_B".into(), sv_galaxy::EXT_K_RGB[2]),
        ("GM_FAINT_MV_MIN".into(), sv_galaxy::FAINT_LUM_MV_MIN),
        ("GM_FAINT_MV_STEP".into(), sv_galaxy::FAINT_LUM_MV_STEP),
        ("GM_FAINT_N".into(), sv_galaxy::FAINT_LUM_N as f64),
        ("GM_ROOT_HALF".into(), ROOT_HALF),
        ("GM_RAY_S0".into(), sv_galaxy::RAY_S0),
        ("GM_RAY_H0".into(), sv_galaxy::RAY_H0),
        ("GM_RAY_RC0".into(), sv_galaxy::RAY_RC0),
        ("GM_RAY_Z1".into(), sv_galaxy::RAY_Z1),
        ("GM_RAY_EPS_S".into(), sv_galaxy::RAY_EPS_S),
        ("GM_RAY_EPS_Z".into(), sv_galaxy::RAY_EPS_Z),
        ("GM_RAY_EPS_C".into(), sv_galaxy::RAY_EPS_C),
    ];
    for i in 0..N_DISK {
        v.push((format!("GM_DISK_HZ_{i}"), DISK_HZ[i]));
        v.push((format!("GM_N_DISK_{i}"), m.n_disk[i]));
    }
    for (i, c) in m.clouds.iter().enumerate() {
        for (n, x) in [("CX", c.center.x), ("CY", c.center.y), ("CZ", c.center.z), ("AX", c.axis.x), ("AY", c.axis.y), ("AZ", c.axis.z), ("VX", c.view.x), ("VY", c.view.y), ("VZ", c.view.z), ("KL", c.k_long), ("KS", c.k_short), ("KD", c.k_depth), ("AMP", c.amp)] {
            v.push((format!("GM_CLOUD_{i}_{n}"), x));
        }
    }
    for i in 0..9 {
        v.push((format!("GM_DUST_NOISE_ROT_{i}"), DUST_NOISE_ROT[i]));
    }
    for i in 0..3 {
        v.push((format!("GM_DUST_NOISE_OFS_{i}"), DUST_NOISE_OFS[i]));
        v.push((format!("GM_THIN_HOLE_{i}"), THIN_HOLE[i]));
        v.push((format!("GM_ARM_AMP_{i}"), ARM_AMP[i]));
        v.push((format!("GM_ARM_DEPLETE_{i}"), ARM_DEPLETE[i]));
        v.push((format!("GM_LONG_BAR_AMP_{i}"), LONG_BAR_AMP[i]));
    }
    for i in 0..2 {
        v.push((format!("GM_ARM_WOB_{i}"), ARM_WOB[i]));
        v.push((format!("GM_ARM_MOD_{i}"), ARM_MOD[i]));
        v.push((format!("GM_ARM_R_CUT_{i}"), ARM_R_CUT[i]));
    }
    for i in 0..4 {
        v.push((format!("GM_ARM_FLOOR_{i}"), ARM_FLOOR[i]));
        v.push((format!("GM_LONG_BAR_R_{i}"), LONG_BAR_R[i]));
    }
    // tabelas por volta de braço e médias por anel
    for k in 0..N_WIND {
        let a = &m.arms[WIND_ARM[k]];
        for (n, x) in [("B_MIN", a.b_min), ("B_MAX", a.b_max), ("TAU_OUT", a.tau_out), ("TAU_IN", a.tau_in), ("B_K", a.b_k), ("LN_RK", a.ln_rk), ("T_LO", a.t_lo), ("T_HI", a.t_hi), ("B_LO2", a.b_lo2), ("DT_LO2", a.dt_lo2), ("B_LO3", a.b_lo3), ("DT_LO3", a.dt_lo3), ("B_HI2", a.b_hi2), ("DT_HI2", a.dt_hi2), ("PH", a.ph), ("OFS", WIND_OFS[k])] {
            v.push((format!("GM_WIND_{n}_{k}"), x));
        }
        for c in 0..4 {
            v.push((format!("GM_WIND_W_{k}_{c}"), a.w[c]));
        }
    }
    for (i, row) in m.arm_mean.iter().enumerate() {
        for c in 0..4 {
            v.push((format!("GM_ARM_MEAN_{i}_{c}"), row[c]));
        }
    }
    v
}

#[test]
fn glsl_constants_match() {
    let glsl = glsl_constants();
    let rust = rust_constants();
    let mut errors = Vec::new();
    for (name, value) in &rust {
        match glsl.get(name) {
            Some(g) if (g - value).abs() <= 2e-7 * value.abs() => {}
            _ => errors.push(format!("const float {name} = {value:e};")),
        }
    }
    for name in glsl.keys() {
        if !rust.iter().any(|(n, _)| n == name) {
            errors.push(format!("// constante GLSL sem par no Rust: {name}"));
        }
    }
    errors.sort();
    assert!(errors.is_empty(), "galaxy_model.glsl desatualizado; valores corretos:\n{}", errors.join("\n"));
    assert!(GALAXY_MODEL_GLSL.contains("const int GM_N_POP = 6;"));
    assert!(GALAXY_MODEL_GLSL.contains(&format!("const int GM_N_WIND = {};", model::N_WIND)));
    assert!(GALAXY_MODEL_GLSL.contains(&format!("const int GM_ARM_MEAN_N = {};", model::ARM_MEAN_N)));
    assert!(GALAXY_MODEL_GLSL.contains(&format!("const int GM_DUST_NOISE_OCT = {};", model::DUST_NOISE_OCT)));
    for f in ["gm_arm_terms", "gm_arm_mean", "gm_disk_surface_arms", "gm_dust_plane_arms", "gm_dust_plane", "gm_disk_surface", "gm_density_disk", "gm_density_bulge", "gm_density_halo", "gm_density", "gm_dust_smooth", "gm_dust_noise", "gm_dust_av_per_pc"] {
        assert!(GALAXY_MODEL_GLSL.contains(&format!("{f}(")), "função {f} ausente do GLSL");
    }
}

/// Transliteração em f32 das funções do GLSL, usando as constantes LIDAS do arquivo GLSL: mede
/// se a precisão simples basta e se os literais do shader reproduzem o modelo em f64.
mod f32_mirror {
    use std::collections::HashMap;

    pub struct Gm(pub HashMap<String, f64>);

    fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    impl Gm {
        fn c(&self, name: &str) -> f32 {
            self.0[name] as f32
        }
        fn c3(&self, name: &str) -> [f32; 3] {
            [self.c(&format!("{name}_0")), self.c(&format!("{name}_1")), self.c(&format!("{name}_2"))]
        }

        fn ci(&self, name: &str, i: usize) -> f32 {
            self.c(&format!("{name}_{i}"))
        }

        /// gm_arm_terms
        fn arm_terms(&self, x: f32, y: f32, r: f32) -> [f32; 4] {
            let tau = std::f32::consts::TAU;
            let rr = r.max(1.0);
            let lnr = rr.ln();
            let beta0 = self.c("GM_PI") - y.atan2(x);
            let sig0 = (336.0 + 0.036 * (rr - 8150.0)).max(120.0);
            let mut s = [0.0f32; 4];
            for k in 0..sv_galaxy::model::N_WIND {
                let w = |n: &str| self.c(&format!("GM_WIND_{n}_{k}"));
                let lo = w("B_MAX") - tau;
                let v = beta0 - lo;
                let b = lo + (v - tau * (v / tau).floor()) + w("OFS");
                let taper = smoothstep(w("B_MIN"), w("B_MIN") + w("TAU_OUT"), b) * (1.0 - smoothstep(w("B_MAX") - w("TAU_IN"), w("B_MAX"), b));
                let ph = w("PH");
                let db = b - w("B_K");
                let ln_arm = w("LN_RK") - w("T_LO") * db.min(0.0) - w("T_HI") * db.max(0.0) - w("DT_LO2") * (b - w("B_LO2")).min(0.0) - w("DT_LO3") * (b - w("B_LO3")).min(0.0) - w("DT_HI2") * (b - w("B_HI2")).max(0.0)
                    + self.c("GM_ARM_WOB_0") * (2.3 * b + ph).sin()
                    + self.c("GM_ARM_WOB_1") * (5.9 * b + 1.7 * ph).sin();
                let u = lnr - ln_arm;
                let d = rr * u;
                let sig = sig0 * (1.0 + self.c("GM_ARM_WIDTH_VAR") * (3.7 * b + 2.3 * ph).sin());
                let x2 = d * d / (2.0 * sig * sig);
                let e_old = (-0.25 * x2).exp();
                let e_mid = e_old * e_old;
                let e_y = e_mid * e_mid;
                let amod = 1.0 + self.c("GM_ARM_MOD_0") * (1.9 * b + 0.7 * ph).sin() + self.c("GM_ARM_MOD_1") * (4.7 * b + 3.1 * ph).sin();
                let gap = smoothstep(-0.95, -0.5, (2.7 * b + 1.3 * ph).sin());
                let chi = self.c("GM_FEATHER_K") * (b + u / self.c("GM_FEATHER_DT")) + 1.5 * (13.0 * b + ph).sin();
                let c = 0.5 + 0.5 * chi.cos();
                let c2 = c * c;
                let c4 = c2 * c2;
                let fea = c4 * c4 * smoothstep(-0.3, 0.7, (0.21 * chi + 2.0 * ph).sin()) * smoothstep(0.4 * sig, sig, d) * (-d.max(0.0) / (self.c("GM_FEATHER_REACH") * sig)).exp();
                let tl = (d + self.c("GM_DUST_LANE_OFS") * sig) / (self.c("GM_DUST_LANE_W") * sig);
                let ed = (-0.5 * tl * tl).exp();
                let ww = [0, 1, 2, 3].map(|c| self.c(&format!("GM_WIND_W_{k}_{c}")));
                let fa = self.c("GM_FEATHER_AMP");
                s[0] += taper * amod * gap * ww[0] * (e_y + fa * fea);
                s[1] += taper * amod * (0.5 + 0.5 * gap) * ww[1] * e_mid;
                s[2] += taper * ww[2] * e_old;
                s[3] += taper * amod * ww[3] * (ed + 0.6 * fa * fea);
            }
            let cut = smoothstep(self.c("GM_ARM_R_CUT_0"), self.c("GM_ARM_R_CUT_1"), r);
            s.map(|v| v * cut)
        }

        /// gm_arm_mean
        fn arm_mean(&self, r: f32) -> [f32; 4] {
            let n = sv_galaxy::model::ARM_MEAN_N;
            let u = (r * (1.0 / self.c("GM_ARM_MEAN_DR"))).min((n - 1) as f32 - 1e-3);
            let i = u as usize;
            let f = u - i as f32;
            std::array::from_fn(|c| {
                let a = self.c(&format!("GM_ARM_MEAN_{i}_{c}"));
                let b = self.c(&format!("GM_ARM_MEAN_{}_{c}", i + 1));
                a * (1.0 - f) + b * f
            })
        }

        pub fn density(&self, p: [f32; 3]) -> [f32; 6] {
            let [x, y, z] = p;
            let r2 = x * x + y * y;
            let r = r2.sqrt();
            let sp = self.arm_terms(x, y, r);
            let sm = self.arm_mean(r);
            let er = (-(r - self.c("GM_R0")) / self.c("GM_THIN_RD")).exp();
            let hole = (-r2 / (self.c("GM_R_HOLE") * self.c("GM_R_HOLE"))).exp();
            let cb = (x * self.c("GM_BAR_COS") + y * self.c("GM_BAR_SIN")) / r.max(1.0);
            let c2 = cb * cb;
            let c4 = c2 * c2;
            let c8 = c4 * c4;
            let bar = smoothstep(self.ci("GM_LONG_BAR_R", 0), self.ci("GM_LONG_BAR_R", 1), r) * (1.0 - smoothstep(self.ci("GM_LONG_BAR_R", 2), self.ci("GM_LONG_BAR_R", 3), r)) * (c8 * c8 * self.c("GM_LONG_BAR_INV_MEAN") - 1.0);
            let (amp, nd, th) = (self.c3("GM_ARM_AMP"), self.c3("GM_N_DISK"), self.c3("GM_THIN_HOLE"));
            let hz = [self.c("GM_DISK_HZ_0"), self.c("GM_DISK_HZ_1"), self.c("GM_DISK_HZ_2"), self.c("GM_DISK_HZ_3")];
            let mut out = [0.0f32; 6];
            for i in 0..3 {
                let dpl = self.ci("GM_ARM_DEPLETE", i);
                let den = sm[i].max(self.ci("GM_ARM_FLOOR", i));
                let dep = dpl + (1.0 - dpl) * sm[i] / den;
                let f = 1.0 - amp[i] * dep + amp[i] * sp[i] / den;
                out[i] = nd[i] * er * (1.0 - th[i] * hole) * f * (1.0 + self.ci("GM_LONG_BAR_AMP", i) * bar) * (-z.abs() / hz[i]).exp();
            }
            out[3] = self.c("GM_N_DISK_3") * (-(r - self.c("GM_R0")) / self.c("GM_THICK_RD")).exp() * (-z.abs() / hz[3]).exp();
            let xb = x * self.c("GM_BAR_COS") + y * self.c("GM_BAR_SIN");
            let yb = y * self.c("GM_BAR_COS") - x * self.c("GM_BAR_SIN");
            let (a, b, c) = (xb / self.c("GM_BULGE_X0"), yb / self.c("GM_BULGE_Y0"), z / self.c("GM_BULGE_Z0"));
            let (s2, cc) = (a * a + b * b, c * c);
            out[4] = self.c("GM_N_BULGE") * (-0.5 * (s2 * s2 + cc * cc).sqrt()).exp();
            let zq = z / self.c("GM_HALO_Q");
            let m2 = r2 + zq * zq + self.c("GM_HALO_RC") * self.c("GM_HALO_RC");
            out[5] = self.c("GM_N_HALO") / (m2 * m2.sqrt());
            out
        }

        /// gm_noise_mix (finalizador do hash), com os bits do GLSL.
        fn noise_mix(mut h: u32) -> u32 {
            h ^= h >> 16;
            h = h.wrapping_mul(0x7feb_352d);
            h ^= h >> 15;
            h = h.wrapping_mul(0x846c_a68b);
            h ^= h >> 16;
            h
        }

        fn noise_corner(&self, h: u32, d: [f32; 3]) -> f32 {
            let h = Self::noise_mix(h);
            let g = [(h & 1023) as f32, ((h >> 10) & 1023) as f32, ((h >> 20) & 1023) as f32].map(|v| v * (2.0 / 1023.0) - 1.0);
            let val = (h.wrapping_mul(0x9e37_79b1) >> 8) as f32 * (2.0 / 16_777_215.0) - 1.0;
            self.c("GM_DUST_NOISE_VAL") * val + g[0] * d[0] + g[1] * d[1] + g[2] * d[2]
        }

        /// gm_grad_value_noise: produtos por eixo incrementais, como no shader.
        fn grad_value_noise(&self, q: [f32; 3]) -> f32 {
            let fl = q.map(f32::floor);
            let f = [q[0] - fl[0], q[1] - fl[1], q[2] - fl[2]];
            let k = [0x8da6_b343u32, 0xd816_3841, 0xcb1a_b31f];
            let h0: [u32; 3] = std::array::from_fn(|i| (fl[i] as i32 as u32).wrapping_mul(k[i]));
            let h1: [u32; 3] = std::array::from_fn(|i| h0[i].wrapping_add(k[i]));
            let u = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
            let corner = |dx: usize, dy: usize, dz: usize| {
                let h = [h0[0], h1[0]][dx] ^ [h0[1], h1[1]][dy] ^ [h0[2], h1[2]][dz];
                self.noise_corner(h, [f[0] - dx as f32, f[1] - dy as f32, f[2] - dz as f32])
            };
            let mix = |a: f32, b: f32, t: f32| a * (1.0 - t) + b * t;
            let x00 = mix(corner(0, 0, 0), corner(1, 0, 0), u[0]);
            let x10 = mix(corner(0, 1, 0), corner(1, 1, 0), u[0]);
            let x01 = mix(corner(0, 0, 1), corner(1, 0, 1), u[0]);
            let x11 = mix(corner(0, 1, 1), corner(1, 1, 1), u[0]);
            mix(mix(x00, x10, u[1]), mix(x01, x11, u[1]), u[2])
        }

        pub fn dust_noise(&self, p: [f32; 3]) -> f32 {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            let th = -self.c("GM_DUST_NOISE_WIND") * (r.max(self.c("GM_DUST_NOISE_WIND_R")) * (1.0 / self.c("GM_R0"))).ln();
            let (s, c) = (th.sin(), th.cos());
            let sc = self.c("GM_DUST_NOISE_SCALE");
            let mut q = [(c * p[0] - s * p[1]) * sc, (s * p[0] + c * p[1]) * sc, p[2] * self.c("GM_DUST_NOISE_ZSTRETCH") * sc];
            let m: [f32; 9] = std::array::from_fn(|i| self.c(&format!("GM_DUST_NOISE_ROT_{i}")));
            let ofs = self.c3("GM_DUST_NOISE_OFS");
            let l = self.c("GM_DUST_NOISE_LACUN");
            let (mut n, mut amp) = (0.0f32, 1.0f32);
            for _ in 0..sv_galaxy::model::DUST_NOISE_OCT {
                n += amp * self.grad_value_noise(q);
                let r = [m[0] * q[0] + m[1] * q[1] + m[2] * q[2], m[3] * q[0] + m[4] * q[1] + m[5] * q[2], m[6] * q[0] + m[7] * q[1] + m[8] * q[2]];
                q = [r[0] * l + ofs[0], r[1] * l + ofs[1], r[2] * l + ofs[2]];
                amp *= self.c("GM_DUST_NOISE_GAIN");
            }
            n * self.c("GM_DUST_NOISE_AMP")
        }

        pub fn dust_av_per_pc(&self, p: [f32; 3]) -> f32 {
            let [x, y, z] = p;
            let r2 = x * x + y * y;
            let r = r2.sqrt();
            let sd = self.arm_terms(x, y, r)[3];
            let sm = self.arm_mean(r)[3];
            let arm = 1.0 + self.c("GM_DUST_ARM_AMP") * (sd - sm) / sm.max(self.ci("GM_ARM_FLOOR", 3));
            let hole = 1.0 - self.c("GM_DUST_HOLE") * (-r2 / (self.c("GM_DUST_R_HOLE") * self.c("GM_DUST_R_HOLE"))).exp();
            let disk = self.c("GM_DUST_A0") * (-(r - self.c("GM_R0")) / self.c("GM_DUST_RD")).exp() * hole * arm;
            let nuc = self.c("GM_DUST_NUC_AV") * (-r2 / (self.c("GM_DUST_NUC_R") * self.c("GM_DUST_NUC_R"))).exp();
            let h = self.c("GM_DUST_HZ") * ((r - self.c("GM_R0")) / self.c("GM_DUST_R_FLARE")).exp();
            let mut s = (disk + nuc) * (-z.abs() / h).exp();
            for i in 0..4 {
                let k = |n: &str| self.c(&format!("GM_CLOUD_{i}_{n}"));
                let d = [x - k("CX"), y - k("CY"), z - k("CZ")];
                let t = d[0] * k("AX") + d[1] * k("AY") + d[2] * k("AZ");
                let u = d[0] * k("VX") + d[1] * k("VY") + d[2] * k("VZ");
                s += k("AMP") * (-(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t - u * u) * k("KS") - t * t * k("KL") - u * u * k("KD")).exp();
            }
            if s < 1e-12 {
                return s;
            }
            s * (self.c("GM_DUST_NOISE_S") * self.dust_noise(p)).exp() * (1.0 / self.c("GM_DUST_NOISE_NORM"))
        }
    }
}

#[test]
fn glsl_f32_mirror_reproduces_model() {
    let gm = f32_mirror::Gm(glsl_constants());
    let mut rng = Rng::new(2024);
    let (mut worst_d, mut worst_dust) = (0.0f64, 0.0f64);
    for i in 0..200_000 {
        // metade dos pontos no disco, metade no volume todo
        let zr = if i % 2 == 0 { 600.0 } else { 30000.0 };
        let p = DVec3::new(rng.f64() * 60000.0 - 30000.0, rng.f64() * 60000.0 - 30000.0, (rng.f64() * 2.0 - 1.0) * zr);
        // o shader recebe a posição já em f32
        let pf = [p.x as f32, p.y as f32, p.z as f32];
        let p = DVec3::new(pf[0] as f64, pf[1] as f64, pf[2] as f64);
        let d64 = model::density(p);
        let d32 = gm.density(pf);
        let tot: f64 = d64.iter().sum();
        for k in 0..N_POP {
            // erro relativo ao total local (populações desprezíveis no ponto não contam)
            let err = (d32[k] as f64 - d64[k]).abs() / tot;
            worst_d = worst_d.max(err);
        }
        let a64 = model::dust_av_per_pc(p);
        let a32 = gm.dust_av_per_pc(pf) as f64;
        if a64 > 1e-9 {
            worst_dust = worst_dust.max((a32 / a64 - 1.0).abs());
        }
    }
    println!("espelho f32: pior erro relativo densidade {worst_d:.2e}, poeira {worst_dust:.2e}");
    assert!(worst_d < 2e-3, "densidade f32 × f64: erro relativo máximo {worst_d:e}");
    assert!(worst_dust < 2e-2, "poeira f32 × f64: erro relativo máximo {worst_dust:e}");
    // no Sol
    let s = gm.density([SUN_POS.x as f32, SUN_POS.y as f32, SUN_POS.z as f32]);
    assert!((s.iter().sum::<f32>() - 0.1).abs() < 1e-5);
}

/// Compila o espelho GLSL com o glslc do Vulkan SDK (pulado se o SDK não estiver instalado).
#[test]
fn glsl_compiles_with_glslc() {
    let exe = if cfg!(windows) { "glslc.exe" } else { "glslc" };
    let glslc = match std::env::var_os("VULKAN_SDK") {
        Some(sdk) => {
            let p = std::path::PathBuf::from(sdk);
            let cand = p.join("Bin").join(exe);
            if cand.exists() { cand } else { p.join("bin").join(exe) }
        }
        None => std::path::PathBuf::from(exe),
    };
    let dir = std::env::temp_dir().join(format!("sv-galaxy-glsl-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("galaxy_model_test.frag");
    let spv = dir.join("galaxy_model_test.spv");
    let shader = format!(
        "#version 450\n{GALAXY_MODEL_GLSL}\nlayout(location = 0) in vec3 v_pos;\nlayout(location = 0) out vec4 o_color;\nlayout(set = 0, binding = 0) uniform sampler2D u_faint;\nvoid main() {{\n    vec3 unres = gm_unresolved_radiance(v_pos, normalize(v_pos.zxy), 6.5, true, u_faint, 1.0, 128, 0.5);\n    float rho[GM_N_POP];\n    gm_density(v_pos, rho);\n    float s = 0.0;\n    for (int i = 0; i < GM_N_POP; i++) {{ s += rho[i]; }}\n    o_color = vec4(s + unres.r + unres.g + unres.b, gm_dust_av_per_pc(v_pos), gm_dust_smooth(v_pos), gm_density_disk(v_pos).x + gm_density_bulge(v_pos) + gm_density_halo(v_pos));\n}}\n"
    );
    std::fs::write(&src, shader).unwrap();
    let result = std::process::Command::new(&glslc).arg("-Werror").arg(&src).arg("-o").arg(&spv).output();
    let outcome = match result {
        Ok(out) => Some((out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())),
        Err(e) => {
            eprintln!("glslc não encontrado ({e}); teste pulado");
            None
        }
    };
    let _ = std::fs::remove_dir_all(&dir);
    if let Some((ok, stderr)) = outcome {
        assert!(ok, "glslc falhou:\n{stderr}");
    }
}


// ------------------------------------------------------------------------------------------
// Luz não resolvida
// ------------------------------------------------------------------------------------------

type Lut = [[f32; 4]; 256];

fn color_lut() -> &'static Lut {
    static L: OnceLock<Lut> = OnceLock::new();
    L.get_or_init(|| sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K))
}

fn faint_table() -> &'static Vec<[f32; 4]> {
    static T: OnceLock<Vec<[f32; 4]>> = OnceLock::new();
    T.get_or_init(|| galaxy().faint_rgb_table(color_lut()))
}

fn lum_y(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Cor de uma estrela como no shader: LUT de 256 entradas interpolada no código de temperatura.
fn lut_color(teff: f32) -> [f64; 3] {
    let lut = color_lut();
    let x = sv_core::types::teff_code(teff) as f64 / 257.0;
    let i = (x as usize).min(254);
    let f = x - i as f64;
    std::array::from_fn(|c| lut[i][c] as f64 * (1.0 - f) + lut[i + 1][c] as f64 * f)
}

/// Estrutura das tabelas de luz fraca e coerência com as estrelas que `generate_chunk` sorteia.
#[test]
fn faint_tables_match_generated_light() {
    use sv_galaxy::{FAINT_LUM_MV_MIN, FAINT_LUM_MV_STEP, FAINT_LUM_N, FAINT_TEFF_N};
    let g = galaxy();
    let table = faint_table();
    assert_eq!(table.len(), N_POP * FAINT_LUM_N);
    for p in 0..N_POP {
        let (lum, teff) = (g.faint_lum_table(p), g.faint_teff_table(p));
        assert_eq!((lum.len(), teff.len()), (FAINT_LUM_N, FAINT_LUM_N * FAINT_TEFF_N));
        assert!((lum[0] as f64 / g.population(p).mean_lum_v - 1.0).abs() < 1e-5, "pop {p}: a coluna 0 tem toda a luz: {} × {}", lum[0], g.population(p).mean_lum_v);
        assert_eq!(lum[FAINT_LUM_N - 1], 0.0, "não há luz além de M_V = +25");
        for i in 0..FAINT_LUM_N {
            let sum: f64 = teff[i * FAINT_TEFF_N..(i + 1) * FAINT_TEFF_N].iter().map(|&v| v as f64).sum();
            assert!((sum - lum[i] as f64).abs() <= 1e-5 * lum[i] as f64 + 1e-12, "pop {p} col {i}: Σ_T {sum} × {}", lum[i]);
            assert!(i == 0 || lum[i] <= lum[i - 1], "cumulativa não crescente");
            let t = table[p * FAINT_LUM_N + i];
            assert!((t[3] as f64 - lum[i] as f64).abs() <= 1e-5 * lum[i] as f64, "a = L_V");
            // a LUT tem Y = 1: a luminância do texel é a própria L_V
            assert!((lum_y([t[0] as f64, t[1] as f64, t[2] as f64]) - t[3] as f64).abs() <= 2e-3 * t[3] as f64, "pop {p} col {i}: {t:?}");
        }
        // população jovem azulada, populações velhas avermelhadas
        let t = table[p * FAINT_LUM_N];
        assert_eq!(t[2] > t[0], p <= 1, "cor total da população {p}: {t:?}");
    }
    // Σ L (e cor) das estrelas geradas mais fracas que M numa caixa de 512 pc ≈ Σ_pop N_pop · tabela
    let node = NodeKey::containing(SUN_POS, 7).unwrap();
    let n_pop = g.expected_node_stars(node);
    let cuts = [17.0, 14.0, 11.0, 9.0, 7.0, 5.5];
    let sums = (0..N_BANDS)
        .into_par_iter()
        .map(|band| {
            let mut acc = [[0.0f64; 4]; 6];
            for s in g.generate_chunk(ck(band, node)) {
                let mv = s.abs_mag();
                let col = lut_color(s.teff);
                let l = s.lum_v as f64;
                for (a, &cut) in acc.iter_mut().zip(&cuts) {
                    if mv > cut {
                        *a = [a[0] + l * col[0], a[1] + l * col[1], a[2] + l * col[2], a[3] + l];
                    }
                }
            }
            acc
        })
        .reduce(|| [[0.0; 4]; 6], |a, b| std::array::from_fn(|i| std::array::from_fn(|c| a[i][c] + b[i][c])));
    for (ci, &cut) in cuts.iter().enumerate() {
        let col = ((cut - FAINT_LUM_MV_MIN) / FAINT_LUM_MV_STEP).round() as usize;
        for c in 0..4 {
            let expect: f64 = (0..N_POP).map(|p| n_pop[p] * table[p * FAINT_LUM_N + col][c] as f64).sum();
            assert!((sums[ci][c] / expect - 1.0).abs() < 0.01, "M_V > {cut}, canal {c}: gerado {} × tabela {expect}", sums[ci][c]);
        }
    }
}

/// Σ L/(4πd²) das estrelas geradas com V ≤ cada m_lim num cone (com a variância de Poisson
/// composta da luminância) — o lado "desenhado" do teste de conservação.
fn resolved_flux(cam: DVec3, axis: DVec3, half_deg: f64, m_lims: &[f64], dust: bool) -> Vec<([f64; 3], f64)> {
    let g = galaxy();
    let n = m_lims.len();
    let thr: Vec<f64> = m_lims.iter().map(|m| 10f64.powf(-0.4 * (m - sv_core::photometry::M_SUN_V)) / 100.0).collect();
    let cos_half = if half_deg >= 180.0 { -1.0 } else { half_deg.to_radians().cos() };
    let four_pi = 4.0 * std::f64::consts::PI;
    let sel = g.select_chunks(cam, m_lims[n - 1], f64::INFINITY, 3.0);
    sel.chunks
        .par_iter()
        .fold(
            || vec![([0.0f64; 3], 0.0f64); n],
            |mut acc, &key| {
                if half_deg < 180.0 {
                    let v = key.node.center() - cam;
                    let (d, r) = (v.length(), key.node.half_size() * 3f64.sqrt());
                    if d > r && (v.dot(axis) / d).clamp(-1.0, 1.0).acos() > half_deg.to_radians() + (r / d).asin() {
                        return acc;
                    }
                }
                for s in g.generate_chunk(key) {
                    let v = s.pos - cam;
                    let d2 = v.length_squared();
                    let e = s.lum_v as f64 / d2;
                    if e < thr[n - 1] || v.dot(axis) < cos_half * d2.sqrt() {
                        continue;
                    }
                    let av = if dust { model::extinction_av(cam, s.pos) } else { 0.0 };
                    let ev = e * 10f64.powf(-0.4 * av);
                    let col = lut_color(s.teff);
                    for k in 0..n {
                        if ev >= thr[k] {
                            for c in 0..3 {
                                acc[k].0[c] += e * col[c] * 10f64.powf(-0.4 * av * sv_galaxy::EXT_K_RGB[c]) / four_pi;
                            }
                            acc[k].1 += (ev / four_pi).powi(2);
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![([0.0f64; 3], 0.0f64); n],
            |a, b| a.iter().zip(&b).map(|(x, y)| (std::array::from_fn(|c| x.0[c] + y.0[c]), x.1 + y.1)).collect(),
        )
}

/// ∫ radiância não resolvida dΩ no cone para cada m_lim (anéis uniformes em θ × azimutes).
fn unresolved_flux(cam: DVec3, axis: DVec3, half_deg: f64, m_lims: &[f64], dust: bool, n_mu: usize, n_phi: usize) -> Vec<[f64; 3]> {
    let g = galaxy();
    let table = faint_table();
    let u = axis.any_orthonormal_vector();
    let v = axis.cross(u);
    let half = half_deg.to_radians().min(std::f64::consts::PI);
    let n = m_lims.len();
    (0..n_mu * n_phi)
        .into_par_iter()
        .map(|idx| {
            let i = idx / n_phi;
            let (th0, th1) = (i as f64 / n_mu as f64 * half, (i + 1) as f64 / n_mu as f64 * half);
            let theta = 0.5 * (th0 + th1);
            let ring = std::f64::consts::TAU * (th0.cos() - th1.cos()) / n_phi as f64;
            let phi = ((idx % n_phi) as f64 + 0.5) / n_phi as f64 * std::f64::consts::TAU;
            let dir = axis * theta.cos() + (u * phi.cos() + v * phi.sin()) * theta.sin();
            let mut out = vec![[0.0; 3]; n];
            g.unresolved_radiance_multi(cam, dir, m_lims, dust, table, &mut out);
            out.iter_mut().for_each(|o| *o = o.map(|x| x * ring));
            out
        })
        .reduce(|| vec![[0.0; 3]; n], |a, b| a.iter().zip(&b).map(|(x, y)| std::array::from_fn(|c| x[c] + y[c])).collect())
}

/// O ponto central: estrelas desenhadas (V ≤ m_lim) + luz não resolvida = total, para qualquer
/// m_lim, câmera e região do céu — dentro do ruído de Poisson das estrelas brilhantes (3σ) mais
/// 1.5% de folga sistemática (malha de contagem × forma fechada, quadratura).
#[test]
fn resolved_plus_unresolved_light_is_conserved() {
    let far = DVec3::new(60000.0, -30000.0, 74000.0).normalize() * 100_000.0;
    let mid = DVec3::new(-15000.0, 10000.0, 24000.0).normalize() * 30_000.0;
    let cases: [(&str, DVec3, DVec3, f64, &[f64], bool, usize, usize); 8] = [
        ("Sol, céu inteiro", SUN_POS, DVec3::Z, 180.0, &[6.0, 9.0, 12.0], false, 96, 192),
        ("Sol, cone 15° centro", SUN_POS, DVec3::X, 15.0, &[6.0, 9.0, 12.0], false, 48, 96),
        ("Sol, cone 15° anticentro", SUN_POS, -DVec3::X, 15.0, &[6.0, 9.0, 12.0], false, 48, 96),
        ("30 kpc, cone 10° centro", mid, -mid.normalize(), 10.0, &[12.0, 15.0], false, 96, 192),
        ("2 kpc acima, cone 15° centro", SUN_POS + DVec3::new(0.0, 0.0, 2000.0), (-SUN_POS - DVec3::new(0.0, 0.0, 2000.0)).normalize(), 15.0, &[9.0, 12.0], false, 48, 96),
        ("bojo, cone 15°", DVec3::new(300.0, -200.0, 150.0), DVec3::new(0.3, 0.8, 0.1).normalize(), 15.0, &[6.0, 9.0], false, 48, 96),
        ("100 kpc, cone 10° centro", far, -far.normalize(), 10.0, &[12.0, 15.0], false, 96, 192),
        ("Sol, cone 10° centro, COM POEIRA", SUN_POS, DVec3::X, 10.0, &[6.0, 9.0, 11.0], true, 48, 96),
    ];
    for (name, cam, axis, half, m_lims, dust, n_mu, n_phi) in cases {
        let mut all = vec![f64::NEG_INFINITY];
        all.extend_from_slice(m_lims);
        let unres = unresolved_flux(cam, axis, half, &all, dust, n_mu, n_phi);
        let res = resolved_flux(cam, axis, half, m_lims, dust);
        let total = lum_y(unres[0]);
        assert!(total > 0.0);
        for (k, &m) in m_lims.iter().enumerate() {
            let sum: [f64; 3] = std::array::from_fn(|c| res[k].0[c] + unres[k + 1][c]);
            let (dev, sigma) = (lum_y(sum) / total - 1.0, res[k].1.sqrt() / total);
            println!("{name}: m_lim {m}: resolvido {:.4e} + não resolvido {:.4e} = {:.4} × total(−∞) (σ_Poisson {:.2}%)", lum_y(res[k].0), lum_y(unres[k + 1]), 1.0 + dev, 100.0 * sigma);
            assert!(lum_y(res[k].0) > 0.0 && lum_y(unres[k + 1]) < total, "{name}: m_lim {m} tem de resolver alguma luz");
            assert!(dev.abs() < 3.0 * sigma + 0.015, "{name}: m_lim {m}: total = {:.4} × total(−∞), σ = {sigma:.4}", 1.0 + dev);
            // cada canal também fecha (a cor da luz não resolvida é a das estrelas que faltam)
            for c in 0..3 {
                let dc = sum[c] / unres[0][c] - 1.0;
                assert!(dc.abs() < 4.0 * sigma + 0.02, "{name}: m_lim {m}, canal {c}: {dc:+.4}");
            }
        }
    }
}

/// De longe, ∫ radiância dΩ = Σ L/(4πd²) da galáxia inteira (contra a malha de contagem, que é
/// de onde as estrelas saem, e contra L_total/(4πd²)).
#[test]
fn unresolved_light_from_afar_is_the_whole_galaxy() {
    let g = galaxy();
    let cam = DVec3::new(60000.0, -30000.0, 74000.0).normalize() * 100_000.0;
    let d = cam.length();
    let half = (ROOT_HALF * 3f64.sqrt() / d).asin().to_degrees();
    let flux = lum_y(unresolved_flux(cam, -cam / d, half, &[f64::NEG_INFINITY], false, 256, 512)[0]);
    let mean_lum: Vec<f64> = (0..N_POP).map(|p| g.population(p).mean_lum_v).collect();
    let n = 1u32 << 6;
    let lattice: f64 = (0..n * n * n)
        .into_par_iter()
        .map(|i| {
            let k = NodeKey { level: 6, x: i & (n - 1), y: (i >> 6) & (n - 1), z: i >> 12 };
            let e = g.expected_node_stars(k);
            (0..N_POP).map(|p| e[p] * mean_lum[p]).sum::<f64>() / (4.0 * std::f64::consts::PI * k.center().distance_squared(cam))
        })
        .sum();
    let naive = g.total_lum_v() / (4.0 * std::f64::consts::PI * d * d);
    println!("100 kpc: ∫I dΩ = {flux:.5e}; malha = {lattice:.5e} ({:+.2}%); L/(4πd²) = {naive:.5e} ({:+.2}%)", 100.0 * (flux / lattice - 1.0), 100.0 * (flux / naive - 1.0));
    assert!((flux / lattice - 1.0).abs() < 0.02, "{flux} × {lattice}");
    assert!((flux / naive - 1.0).abs() < 0.05, "{flux} × {naive}");
}

/// Casos-limite da radiância de referência e erro do laço rápido (o do GLSL).
#[test]
fn unresolved_radiance_limits_and_fast_loop() {
    let g = galaxy();
    let table = faint_table();
    let dirs = [DVec3::X, -DVec3::X, DVec3::Z, DVec3::new(0.5, 0.8, 0.1).normalize(), DVec3::new(0.9, -0.2, -0.05).normalize()];
    for (ci, &cam) in [SUN_POS, DVec3::new(300.0, -200.0, 150.0), DVec3::new(-15000.0, 10000.0, 24000.0)].iter().enumerate() {
        for &dir in &dirs {
            let dir = if ci == 2 { (dir * 6000.0 - cam).normalize() } else { dir };
            let all = lum_y(g.unresolved_radiance(cam, dir, f64::NEG_INFINITY, false, table));
            let m12 = lum_y(g.unresolved_radiance(cam, dir, 12.0, false, table));
            let m6 = lum_y(g.unresolved_radiance(cam, dir, 6.0, false, table));
            let dusty = lum_y(g.unresolved_radiance(cam, dir, 6.0, true, table));
            assert!(all > 0.0 && m6 <= all && m12 <= m6 && dusty <= m6 * 1.000_001, "{cam:?} {dir:?}: {all} {m6} {m12} {dusty}");
            // tudo resolvido: nada sobra
            assert_eq!(g.unresolved_radiance(cam, dir, 80.0, false, table), [0.0; 3]);
            // o laço rápido converge para a referência
            for dust in [false, true] {
                let reference = lum_y(g.unresolved_radiance(cam, dir, 6.5, dust, table));
                let (fast, steps) = g.unresolved_radiance_fast(cam, dir, 6.5, dust, table, 0.1, 4096, 0.5);
                assert!(steps < 1500 && (lum_y(fast) / reference - 1.0).abs() < 0.02, "{cam:?} {dir:?} poeira {dust}: rápido {} ({steps} passos) × referência {reference}", lum_y(fast));
                // qualidade padrão, sem poeira: poucos % com ~30–90 passos; o teto de passos não perde luz
                if !dust {
                    let (std, n) = g.unresolved_radiance_fast(cam, dir, 6.5, false, table, 1.0, 4096, 0.5);
                    assert!(n <= 100 && (lum_y(std) / reference - 1.0).abs() < 0.05, "{cam:?} {dir:?}: k = 1 dá {} em {n} passos × {reference}", lum_y(std));
                    let (capped, n) = g.unresolved_radiance_fast(cam, dir, 6.5, false, table, 1.0, 24, 0.5);
                    assert!(n <= 24 && lum_y(capped) > 0.3 * reference && lum_y(capped) < 3.0 * reference, "{cam:?} {dir:?}: 24 passos dão {} × {reference}", lum_y(capped));
                }
            }
        }
    }
    // raio que não cruza o cubo raiz
    assert_eq!(g.unresolved_radiance(DVec3::new(0.0, 0.0, 50_000.0), DVec3::X, 6.0, true, table), [0.0; 3]);
    assert_eq!(g.unresolved_radiance_fast(DVec3::new(0.0, 0.0, 50_000.0), DVec3::X, 6.0, true, table, 1.0, 64, 0.5), ([0.0; 3], 0));
    // optical_depth_av é a mesma integral de extinction_av
    let av = sv_galaxy::optical_depth_av(SUN_POS, DVec3::X, 3000.0);
    assert!((av - model::extinction_av(SUN_POS, SUN_POS + DVec3::X * 3000.0)).abs() < 1e-12 && av > 1.0);
}


// ------------------------------------------------------------------------- agrupamento das jovens

#[test]
fn young_stars_are_clustered_and_old_ones_are_not() {
    let g = galaxy();
    let lv = g.cluster_levels();
    // supergigantes em grupos pequenos, anãs jovens só em complexos grandes
    assert!(lv[0] >= 11 && lv[1] >= 11, "{lv:?}");
    assert!(lv[9] >= 7 && lv[9] <= 10, "{lv:?}");
    // Intensidade com a cascata ÷ densidade suave, por nó de 128 pc num bloco de 2 × 2 kpc em
    // volta do Sol: espalhada (log-normal) na banda das gigantes B, ~1 numa banda dominada por
    // anãs velhas.
    let base = NodeKey::containing(SUN_POS, 9).unwrap();
    let nodes: Vec<NodeKey> = (0..512u32).map(|i| NodeKey { level: 9, x: base.x - 8 + i % 16, y: base.y - 8 + (i / 16) % 16, z: base.z - 1 + i / 256 }).collect();
    let log_ratio_sd = |band: usize| -> f64 {
        let r: Vec<f64> = nodes
            .iter()
            .filter_map(|&n| {
                let e = g.expected_node_stars(n);
                let smooth: f64 = (0..N_POP).map(|p| e[p] * g.population(p).frac[band]).sum();
                (smooth > 0.0).then(|| (g.expected_chunk_count(ck(band, n)) / smooth).ln())
            })
            .collect();
        let m = r.iter().sum::<f64>() / r.len() as f64;
        (r.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / r.len() as f64).sqrt()
    };
    let (sd2, sd16) = (log_ratio_sd(2), log_ratio_sd(16));
    eprintln!("dp ln λ: banda 2 {sd2:.2}, banda 4 {:.2}, banda 9 {:.3}, banda 16 {sd16:.3}", log_ratio_sd(4), log_ratio_sd(9));
    assert!(sd2 > 0.8, "banda 2: dp de ln(λ/λ_suave) = {sd2:.3}");
    assert!(sd16 < 0.05, "banda 16: dp de ln(λ/λ_suave) = {sd16:.3}");
    // e as estrelas geradas seguem: os 10% de nós de maior λ têm boa parte das estrelas
    let mut lam: Vec<(f64, NodeKey)> = nodes.iter().map(|&n| (g.expected_chunk_count(ck(2, n)), n)).collect();
    lam.sort_by(|a, b| b.0.total_cmp(&a.0));
    let count = |v: &[(f64, NodeKey)]| v.iter().map(|(_, n)| g.chunk_count(ck(2, *n))).sum::<u64>() as f64;
    let (top, total) = (count(&lam[..lam.len() / 10]), count(&lam));
    eprintln!("10% dos nós com {top} de {total} estrelas da banda 2");
    assert!(total > 50.0 && top > 0.35 * total, "{top} de {total} nos 10% mais densos");
}
