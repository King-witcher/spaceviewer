//! Catálogo HYG real + galáxia: a mesma preparação do app (`build_galaxy` em src/main.rs).
//! Pulado sem o arquivo do HYG.

use rayon::prelude::*;
use sv_core::frame::SUN_POS;
use sv_core::photometry::apparent_mag;
use sv_core::Star;
use sv_galaxy::{sun_av, DistanceQuery, Galaxy};

fn prepared() -> Option<(sv_catalog::Catalog, Galaxy)> {
    let path = sv_catalog::find_hyg_file()?;
    let mut cat = sv_catalog::load_hyg_with_cache(&path, None).ok()?;
    let mut g = Galaxy::new(vec![], f64::NEG_INFINITY);
    sv_galaxy::sun::sun_extinction();
    cat.apply_extinction(sun_av);
    cat.place_unplaced(|u| {
        let (teff_spect, kind) = u.spect_hints();
        let h = sv_core::octree::splitmix64(u.names.hyg_id as u64 ^ 0x0D15_7A9C);
        g.estimate_distance(&DistanceQuery { dir: u.dir_world(), v: u.names.mag as f64, bv: u.names.ci.map(f64::from), teff_spect, kind, u: (h >> 11) as f64 / (1u64 << 53) as f64 })
    });
    g.set_catalog(cat.stars.clone(), sv_catalog::completeness_mag());
    Some((cat, g))
}

#[test]
fn catalog_and_procedurals_add_up_to_the_model() {
    let Some((cat, g)) = prepared() else {
        eprintln!("AVISO: HYG ausente; teste pulado");
        return;
    };
    // estrelas sem paralaxe: quase todas colocadas, além de ~300 pc, e a V vista do Sol (com a
    // poeira do modelo) reproduz a do catálogo
    let est: Vec<usize> = (0..cat.len()).filter(|&i| cat.names[i].dist_estimated).collect();
    assert!(est.len() > 10_000, "{}", est.len());
    for &i in &est {
        let (s, n) = (&cat.stars[i], &cat.names[i]);
        let d = s.pos.distance(SUN_POS);
        assert!((d / n.dist_pc - 1.0).abs() < 1e-9 && d > 100.0, "{} d = {d}", n.display_name());
        let m = apparent_mag(s.abs_mag(), d) + sun_av(s.pos);
        assert!((m - n.mag as f64).abs() < 0.01, "{}: V {m:.3} × {}", n.display_name(), n.mag);
    }
    let mut d_bright: Vec<f64> = est.iter().filter(|&&i| cat.names[i].mag <= 7.5).map(|&i| cat.names[i].dist_pc).collect();
    d_bright.sort_by(f64::total_cmp);
    let med = d_bright[d_bright.len() / 2];
    assert!(d_bright.len() > 800 && (700.0..3000.0).contains(&med), "{} estrelas, mediana {med:.0} pc", d_bright.len());

    // procedurais vistas do Sol: nenhuma com V observada < 7.5; entre 8 e 9.5, catálogo +
    // procedurais ≈ modelo puro (sem catálogo) a 30–1000 pc
    let pure = Galaxy::new(vec![], f64::NEG_INFINITY);
    let m_obs = |s: &Star| apparent_mag(s.abs_mag(), s.pos.distance(SUN_POS)) + sun_av(s.pos);
    let in_box = |s: &Star| {
        let d = s.pos.distance(SUN_POS);
        let m = m_obs(s);
        (30.0..1000.0).contains(&d) && (8.0..9.5).contains(&m)
    };
    let sel = pure.select_chunks(SUN_POS, 9.5, f64::INFINITY, 3.0);
    let (n_model, n_proc, n_bright) = sel
        .chunks
        .par_iter()
        .map(|k| {
            let a = pure.generate_chunk(*k).iter().filter(|s| in_box(s)).count();
            let with = g.generate_chunk(*k);
            let procs = with.iter().filter(|s| s.catalog_index == Star::PROCEDURAL);
            let b = procs.clone().filter(|s| in_box(s)).count();
            let c = procs.filter(|s| m_obs(s) < 7.5 - 1e-6).count();
            (a, b, c)
        })
        .reduce(|| (0, 0, 0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
    assert_eq!(n_bright, 0, "procedurais mais brilhantes que V = 7.5 vistas do Sol");
    let n_cat = cat.stars.iter().skip(1).filter(|s| in_box(s)).count();
    let ratio = (n_cat + n_proc) as f64 / n_model as f64;
    assert!((ratio - 1.0).abs() < 0.05, "catálogo {n_cat} + procedurais {n_proc} = {} × modelo {n_model} ({ratio:.3})", n_cat + n_proc);
    assert!(n_proc > n_cat / 2 && n_cat > 30_000, "catálogo {n_cat}, procedurais {n_proc}");
}
