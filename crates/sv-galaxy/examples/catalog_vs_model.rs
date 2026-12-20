//! Catálogo HYG × modelo procedural vistos do Sol: luminosidade, distância e completeza.
//!
//! cargo run --release -p sv-galaxy --example catalog_vs_model [-- m_max]
//!
//! Monta o catálogo como o app (desavermelhado, estrelas sem paralaxe colocadas pela posterior)
//! e compara, por caixa (magnitude observada, distância ao Sol): catálogo, procedurais que
//! sobrevivem ao filtro de completeza e o modelo puro (sem catálogo). O alvo é
//! catálogo + procedurais ≈ modelo (≥ onde o catálogo tem mais que o modelo).

use rayon::prelude::*;
use sv_core::frame::SUN_POS;
use sv_core::photometry::apparent_mag;
use sv_core::Star;
use sv_galaxy::{sun_av, DistanceQuery, Galaxy};

const MB0: f64 = 4.0; // m_obs
const MBW: f64 = 0.5;
const NM: usize = 20;
const DBW: f64 = 0.25; // log10 d
const ND: usize = 19;
const AB0: f64 = -9.0; // M_V
const ABW: f64 = 1.0;
const NA: usize = 26;

#[derive(Clone)]
struct H {
    md: Vec<f64>,  // [m][d]
    ad7: Vec<f64>, // [M][d], m_obs < 7
}
impl H {
    fn new() -> H {
        H { md: vec![0.0; NM * ND], ad7: vec![0.0; NA * ND] }
    }
    fn add(&mut self, s: &Star) {
        let d = s.pos.distance(SUN_POS);
        if !(d > 0.0) {
            return;
        }
        let m = apparent_mag(s.abs_mag(), d) + sun_av(s.pos);
        let id = (d.max(1.0).log10() / DBW).floor() as usize;
        if id >= ND {
            return;
        }
        let im = ((m - MB0) / MBW).floor();
        if im >= 0.0 && (im as usize) < NM {
            self.md[im as usize * ND + id] += 1.0;
        }
        let ia = ((s.abs_mag() - AB0) / ABW).floor();
        if m < 7.0 && ia >= 0.0 && (ia as usize) < NA {
            self.ad7[ia as usize * ND + id] += 1.0;
        }
    }
    fn merge(mut self, o: H) -> H {
        self.md.iter_mut().zip(&o.md).for_each(|(a, b)| *a += b);
        self.ad7.iter_mut().zip(&o.ad7).for_each(|(a, b)| *a += b);
        self
    }
}

fn procedural(g: &Galaxy, m_max: f64) -> H {
    let sel = g.select_chunks(SUN_POS, m_max, f64::INFINITY, 3.0);
    sel.chunks
        .par_iter()
        .fold(H::new, |mut h, k| {
            for s in g.generate_chunk(*k) {
                if s.catalog_index == Star::PROCEDURAL && apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS)) < m_max {
                    h.add(&s);
                }
            }
            h
        })
        .reduce(H::new, H::merge)
}

fn main() {
    let m_max: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(11.0);
    let t = std::time::Instant::now();
    let mut cat = sv_catalog::load_hyg(&sv_catalog::find_hyg_file().expect("HYG")).unwrap();
    let mut g = Galaxy::new(vec![], f64::NEG_INFINITY);
    let te = std::time::Instant::now();
    sv_galaxy::sun::sun_extinction();
    println!("tabela de extinção do Sol: {:.0} ms", te.elapsed().as_secs_f64() * 1e3);
    let pure = procedural(&g, m_max);
    let t1 = std::time::Instant::now();
    cat.apply_extinction(sun_av);
    let t2 = std::time::Instant::now();
    let n_unplaced = cat.unplaced.len();
    let placed = cat.place_unplaced(|u| {
        let (teff_spect, kind) = u.spect_hints();
        let h = sv_core::octree::splitmix64(u.names.hyg_id as u64 ^ 0xD15_7A9CE);
        g.estimate_distance(&DistanceQuery { dir: u.dir_world(), v: u.names.mag as f64, bv: u.names.ci.map(f64::from), teff_spect, kind, u: (h >> 11) as f64 / (1u64 << 53) as f64 })
    });
    let t3 = std::time::Instant::now();
    g.set_catalog(cat.stars.clone(), sv_catalog::completeness_mag());
    println!(
        "desavermelhar {:.0} ms; colocar {placed} de {n_unplaced} sem paralaxe {:.0} ms; set_catalog {:.0} ms (total {:.1} s)",
        (t2 - t1).as_secs_f64() * 1e3,
        (t3 - t2).as_secs_f64() * 1e3,
        t3.elapsed().as_secs_f64() * 1e3,
        t.elapsed().as_secs_f64()
    );
    sky_groups(&cat);
    let kept = procedural(&g, m_max);
    let mut hc = H::new();
    cat.stars.iter().skip(1).for_each(|s| hc.add(s));

    // distâncias sorteadas das sem paralaxe, por V
    let est: Vec<(f32, f64)> = cat.names.iter().filter(|n| n.dist_estimated).map(|n| (n.mag, n.dist_pc)).collect();
    for (lo, hi) in [(-2.0f32, 6.0f32), (6.0, 7.5), (7.5, 9.0), (9.0, 15.0)] {
        let mut d: Vec<f64> = est.iter().filter(|e| e.0 >= lo && e.0 < hi).map(|e| e.1).collect();
        d.sort_by(f64::total_cmp);
        if d.is_empty() {
            continue;
        }
        let q = |f: f64| d[((d.len() - 1) as f64 * f) as usize];
        println!("  sem paralaxe V {lo}..{hi}: {} estrelas, d (pc) p10 {:.0}  mediana {:.0}  p90 {:.0}", d.len(), q(0.1), q(0.5), q(0.9));
    }

    let dlab = |j: usize| format!("{:.0}", 10f64.powf(j as f64 * DBW));
    println!("\n== m_obs < 7: catálogo / modelo por (M_V, distância ≥ rótulo) ==");
    print!("{:>5}", "M_V");
    for j in 0..ND {
        print!(" {:>11}", dlab(j));
    }
    println!();
    for a in 0..NA {
        let tc: f64 = (0..ND).map(|j| hc.ad7[a * ND + j]).sum();
        let tp: f64 = (0..ND).map(|j| pure.ad7[a * ND + j]).sum();
        if tc + tp == 0.0 {
            continue;
        }
        print!("{:>5.0}", AB0 + a as f64 * ABW);
        for j in 0..ND {
            let (c, p) = (hc.ad7[a * ND + j], pure.ad7[a * ND + j]);
            if c + p == 0.0 { print!(" {:>11}", ".") } else { print!(" {:>5}/{:<5}", c, p) }
        }
        println!("  {tc}/{tp} = {:.2}", tc / tp.max(1.0));
    }

    println!("\n== (catálogo + procedurais mantidas) / modelo, por (m_obs, distância ≥ rótulo); [proc. mantidas / modelo] ==");
    print!("{:>5}", "m");
    for j in 0..ND {
        print!(" {:>10}", dlab(j));
    }
    println!(" {:>9} {:>9} {:>9} {:>6}", "cat", "proc", "modelo", "razão");
    for i in 0..NM {
        let m = MB0 + i as f64 * MBW;
        if m + MBW > m_max {
            break;
        }
        print!("{:>5.1}", m);
        let (mut tc, mut tk, mut tp) = (0.0, 0.0, 0.0);
        for j in 0..ND {
            let (c, k, p) = (hc.md[i * ND + j], kept.md[i * ND + j], pure.md[i * ND + j]);
            tc += c;
            tk += k;
            tp += p;
            if p < 10.0 { print!(" {:>10}", if c + k > 0.0 { format!("{}+{}", c, k) } else { ".".into() }) } else { print!(" {:>4.2}[{:>4.2}]", (c + k) / p, k / p) }
        }
        println!(" {:>9} {:>9} {:>9} {:>6.2}", tc, tk, tp, (tc + tk) / tp.max(1.0));
    }
}

#[allow(dead_code)]
pub fn sky_groups(cat: &sv_catalog::Catalog) {
    use std::collections::HashMap;
    let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, n) in cat.names.iter().enumerate() {
        if !n.dist_estimated {
            continue;
        }
        let d = (cat.stars[i].pos - SUN_POS).normalize();
        let (l, b) = (d.y.atan2(d.x).to_degrees().rem_euclid(360.0), d.z.asin().to_degrees());
        cells.entry(((l * b.to_radians().cos() / 1.5).floor() as i32, (b / 1.5).floor() as i32)).or_default().push(i);
    }
    let mut v: Vec<_> = cells.into_iter().collect();
    v.sort_by_key(|(_, x)| std::cmp::Reverse(x.len()));
    for ((_, _), idx) in v.iter().take(12) {
        let d = (cat.stars[idx[0]].pos - SUN_POS).normalize();
        let (l, b) = (d.y.atan2(d.x).to_degrees().rem_euclid(360.0), d.z.asin().to_degrees());
        let mut ds: Vec<f64> = idx.iter().map(|&i| cat.names[i].dist_pc).collect();
        ds.sort_by(f64::total_cmp);
        let vs: Vec<f32> = idx.iter().map(|&i| cat.names[i].mag).collect();
        println!("  l={l:6.1} b={b:6.1}: {} estrelas, V {:.1}..{:.1}, d {:.0}..{:.0} (mediana {:.0}) ex.: {} {}", idx.len(), vs.iter().cloned().fold(99.0, f32::min), vs.iter().cloned().fold(-99.0, f32::max), ds[0], ds[ds.len() - 1], ds[ds.len() / 2], cat.names[idx[0]].display_name(), cat.names[idx[0]].spect);
    }
}
