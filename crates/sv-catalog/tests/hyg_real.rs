//! Testes com o arquivo real do HYG (`data/hyg/hygdata_v41.csv[.gz]`). Se o arquivo não estiver
//! disponível os testes são pulados (com aviso), para não quebrar checkouts sem os dados.

use std::path::PathBuf;
use std::sync::OnceLock;

use glam::DVec3;
use sv_catalog::{find_hyg_file, load_hyg_with_cache, Catalog};
use sv_core::frame::{radec_to_world, AU_PC, SUN_POS};
use sv_core::StarKind;

fn catalog() -> Option<&'static Catalog> {
    static CAT: OnceLock<Option<Catalog>> = OnceLock::new();
    CAT.get_or_init(|| {
        let Some(path) = find_hyg_file() else {
            eprintln!("AVISO: arquivo do HYG não encontrado; testes com dados reais pulados");
            return None;
        };
        Some(load_hyg_with_cache(&path, None).expect("HYG deve carregar"))
    })
    .as_ref()
}

fn star(cat: &Catalog, name: &str) -> usize {
    cat.find(name).unwrap_or_else(|| panic!("{name} não encontrada"))
}

/// (longitude, latitude) galácticas em graus da direção Sol → estrela.
fn galactic(cat: &Catalog, i: usize) -> (f64, f64) {
    let d = (cat.stars[i].pos - SUN_POS).normalize();
    (d.y.atan2(d.x).to_degrees().rem_euclid(360.0), d.z.asin().to_degrees())
}

#[test]
fn structure_and_sun() {
    let Some(cat) = catalog() else { return };
    assert_eq!(cat.stars.len(), cat.names.len());
    assert!((105_000..115_000).contains(&cat.len()), "total = {}", cat.len());
    for (i, s) in cat.stars.iter().enumerate() {
        assert_eq!(s.catalog_index as usize, i);
    }
    let (sun, names) = cat.get(0).unwrap();
    assert_eq!(sun.pos, SUN_POS);
    assert_eq!((sun.lum_v, sun.teff, sun.radius_rsun, sun.kind), (1.0, 5772.0, 1.0, StarKind::MainSequence));
    assert_eq!(names.proper, "Sol");
    assert_eq!(names.display_name(), "Sol");
    assert_eq!(names.hyg_id, 0);
    assert_eq!(cat.find("sol"), Some(0));
    // só o Sol tem id 0 e distância 0
    assert!(cat.names[1..].iter().all(|n| n.hyg_id != 0 && n.dist_pc > 0.0 && n.dist_pc < 100_000.0));
}

#[test]
fn all_values_sane() {
    let Some(cat) = catalog() else { return };
    for (i, (s, n)) in cat.stars.iter().zip(&cat.names).enumerate() {
        let ctx = || format!("#{i} {} ({:?})", n.display_name(), s);
        assert!(s.pos.is_finite(), "{}", ctx());
        assert!(s.lum_v.is_finite() && s.lum_v > 0.0, "{}", ctx());
        assert!((500.0..=200_000.0).contains(&s.teff), "{}", ctx());
        assert!(s.radius_rsun > 0.0 && s.radius_rsun <= 1500.0, "{}", ctx());
        match s.kind {
            StarKind::WhiteDwarf => assert!(s.radius_rsun <= 0.03, "{}", ctx()),
            StarKind::BrownDwarf => assert!(s.radius_rsun <= 0.15, "{}", ctx()),
            _ => assert!(s.radius_rsun >= 0.08, "{}", ctx()),
        }
        assert!(n.mag.is_finite(), "{}", ctx());
        if i > 0 {
            // a posição fica exatamente na distância do catálogo
            let d = cat.distance_from_sun(i);
            assert!((d / n.dist_pc - 1.0).abs() < 1e-9, "{}: {d} vs {}", ctx(), n.dist_pc);
        }
    }
}

#[test]
fn apparent_magnitudes_match_catalog() {
    let Some(cat) = catalog() else { return };
    // V recalculada (lum_v + posição) deve reproduzir a V do catálogo; o HYG v4.1 tem 1 linha
    // com absmag incoerente com mag/dist (id 119616).
    let off: Vec<usize> =
        (1..cat.len()).filter(|&i| (cat.apparent_mag_from_sun(i) - cat.names[i].mag as f64).abs() > 0.002).collect();
    assert!(off.len() <= 3, "{} estrelas com V incoerente, ex.: {:?}", off.len(), &off[..off.len().min(5)]);

    // contagens acumuladas (o céu real tem ≈ 5000 estrelas até V = 6 e ≈ 15000 até V = 7)
    let count = |lim: f64| (1..cat.len()).filter(|&i| cat.names[i].mag as f64 <= lim).count();
    let (n6, n65, n7, n75, n8, n9) = (count(6.0), count(6.5), count(7.0), count(7.5), count(8.0), count(9.0));
    assert!((4800..5200).contains(&n6), "V<=6: {n6}");
    assert!((8300..9300).contains(&n65), "V<=6.5: {n65}");
    assert!((14_000..16_500).contains(&n7), "V<=7: {n7}");
    assert!((23_000..28_000).contains(&n75), "V<=7.5: {n75}");
    assert!(n8 > n75 && n9 > n8);
    // incompleteza além de ~7.5: o crescimento por magnitude cai bem abaixo do ×3 do céu real
    assert!((n9 as f64) / (n8 as f64) < 2.3, "{n8} -> {n9}");
    assert!((n7 as f64) / (n6 as f64) > 2.8, "{n6} -> {n7}");
}

#[test]
fn sirius() {
    let Some(cat) = catalog() else { return };
    let i = star(cat, "Sirius");
    let (s, n) = cat.get(i).unwrap();
    assert!((cat.distance_from_sun(i) - 2.637).abs() < 0.005);
    assert!((cat.apparent_mag_from_sun(i) + 1.45).abs() < 0.03, "{}", cat.apparent_mag_from_sun(i));
    assert!((s.teff - 9900.0).abs() < 400.0, "{}", s.teff);
    assert!((s.radius_rsun - 1.71).abs() < 0.15, "{}", s.radius_rsun);
    assert!((s.lum_v - 22.5).abs() < 1.5, "{}", s.lum_v);
    assert_eq!(s.kind, StarKind::MainSequence);
    assert_eq!((n.hip, n.hd, n.hr), (Some(32349), Some(48915), Some(2491)));
    assert_eq!((n.con, n.gliese.as_str(), n.bf.as_str()), ("CMa", "Gl 244A", "9Alp CMa"));
    let (l, b) = galactic(cat, i);
    assert!((l - 227.23).abs() < 0.02 && (b + 8.89).abs() < 0.02, "l={l} b={b}");
    assert_eq!(cat.find("HIP 32349"), Some(i));
    assert_eq!(cat.find("alp cma"), Some(i));
    assert_eq!(cat.find("hr2491"), Some(i));
    // Sirius B: anã branca DA2 logo ao lado
    let b = star(cat, "Gl 244B");
    assert_eq!(cat.stars[b].kind, StarKind::WhiteDwarf);
    assert!((cat.stars[b].radius_rsun - 0.0084).abs() < 0.002, "{}", cat.stars[b].radius_rsun);
    assert!((cat.stars[b].pos - s.pos).length() < 100.0 * AU_PC);
}

#[test]
fn vega_and_betelgeuse() {
    let Some(cat) = catalog() else { return };
    let i = star(cat, "Vega");
    let s = cat.stars[i];
    assert!((cat.distance_from_sun(i) - 7.68).abs() < 0.02);
    assert!((cat.apparent_mag_from_sun(i) - 0.03).abs() < 0.02);
    assert!((s.teff - 9600.0).abs() < 700.0, "{}", s.teff);
    assert!((s.radius_rsun - 2.5).abs() < 0.4, "{}", s.radius_rsun);
    assert_eq!(s.kind, StarKind::MainSequence);

    let i = star(cat, "Betelgeuse");
    let s = cat.stars[i];
    assert!((cat.distance_from_sun(i) - 152.7).abs() < 0.5);
    assert!((cat.apparent_mag_from_sun(i) - 0.45).abs() < 0.02);
    assert!((s.teff - 3600.0).abs() < 250.0, "{}", s.teff);
    assert!(s.radius_rsun > 400.0 && s.radius_rsun < 1100.0, "{}", s.radius_rsun);
    assert_eq!(s.kind, StarKind::Supergiant);
    assert!(s.lum_v > 5000.0);
}

#[test]
fn nearest_stars() {
    let Some(cat) = catalog() else { return };
    let a = star(cat, "Rigil Kentaurus");
    let b = star(cat, "Toliman");
    let p = star(cat, "Proxima Centauri");
    let barnard = star(cat, "Barnard's Star");
    for &i in &[a, b, p, barnard] {
        assert_eq!(cat.stars[i].kind, StarKind::MainSequence, "{}", cat.names[i].display_name());
    }
    // Alpha Centauri A/B
    assert!((cat.distance_from_sun(a) - 1.325).abs() < 0.01);
    assert!((cat.apparent_mag_from_sun(a) + 0.01).abs() < 0.02);
    assert!((cat.apparent_mag_from_sun(b) - 1.35).abs() < 0.02);
    assert!((cat.stars[a].teff - 5790.0).abs() < 300.0, "{}", cat.stars[a].teff);
    assert!((cat.stars[b].teff - 5260.0).abs() < 300.0, "{}", cat.stars[b].teff);
    assert!((cat.stars[a].radius_rsun - 1.22).abs() < 0.2, "{}", cat.stars[a].radius_rsun);
    assert!((cat.stars[b].radius_rsun - 0.86).abs() < 0.15, "{}", cat.stars[b].radius_rsun);
    let sep = (cat.stars[a].pos - cat.stars[b].pos).length() / AU_PC;
    assert!(sep > 5.0 && sep < 40.0, "separação A–B = {sep} AU");
    // Proxima: a mais próxima do catálogo, a ~13000 AU de Alpha Cen
    assert!((cat.distance_from_sun(p) - 1.296).abs() < 0.01);
    assert!((cat.apparent_mag_from_sun(p) - 11.01).abs() < 0.05);
    assert!((cat.stars[p].teff - 3050.0).abs() < 200.0, "{}", cat.stars[p].teff);
    assert!((cat.stars[p].radius_rsun - 0.15).abs() < 0.05, "{}", cat.stars[p].radius_rsun);
    let nearest = (1..cat.len()).min_by(|&x, &y| cat.names[x].dist_pc.total_cmp(&cat.names[y].dist_pc)).unwrap();
    assert_eq!(nearest, p);
    let to_acen = (cat.stars[p].pos - cat.stars[a].pos).length() / AU_PC;
    assert!(to_acen > 8000.0 && to_acen < 20000.0, "{to_acen} AU");
    // Barnard
    assert!((cat.distance_from_sun(barnard) - 1.824).abs() < 0.01);
    assert!((cat.apparent_mag_from_sun(barnard) - 9.54).abs() < 0.03);
    assert!((cat.stars[barnard].teff - 3200.0).abs() < 200.0, "{}", cat.stars[barnard].teff);
    assert!((cat.stars[barnard].radius_rsun - 0.19).abs() < 0.05, "{}", cat.stars[barnard].radius_rsun);
    assert_eq!(cat.find("Gl 699"), Some(barnard));
}

#[test]
fn kinds_of_known_stars() {
    let Some(cat) = catalog() else { return };
    for (name, kind) in [
        ("Arcturus", StarKind::Giant),
        ("Aldebaran", StarKind::Giant),
        ("Pollux", StarKind::Giant),
        ("Rigel", StarKind::Supergiant),
        ("Deneb", StarKind::Supergiant),
        ("Antares", StarKind::Supergiant),
        ("Canopus", StarKind::Supergiant),
        ("Procyon", StarKind::Subgiant),
        ("Regulus", StarKind::MainSequence),
        ("Fomalhaut", StarKind::MainSequence),
        ("Van Maanen's Star", StarKind::WhiteDwarf),
    ] {
        assert_eq!(cat.stars[star(cat, name)].kind, kind, "{name}");
    }
    let arcturus = cat.stars[star(cat, "Arcturus")];
    assert!((arcturus.radius_rsun - 25.4).abs() < 4.0, "{}", arcturus.radius_rsun);
    assert!((arcturus.teff - 4290.0).abs() < 200.0);
    let vm = cat.stars[star(cat, "Van Maanen's Star")];
    assert!((vm.radius_rsun - 0.011).abs() < 0.003 && (vm.teff - 6130.0).abs() < 400.0, "{vm:?}");
}

#[test]
fn sky_directions() {
    let Some(cat) = catalog() else { return };
    // Sgr A* fica em +X e o polo norte galáctico em +Z (convenção de mundo)
    let dir = |ra: f64, dec: f64| radec_to_world(ra.to_radians(), dec.to_radians(), 1.0) - SUN_POS;
    assert!(dir(266.41683, -29.00781).angle_between(DVec3::X).to_degrees() < 0.1);
    assert!(dir(192.85948, 27.12825).angle_between(DVec3::Z).to_degrees() < 0.01);
    // Polaris a < 1° do polo norte celeste; o polo celeste está em b = +27.13°
    let ncp = dir(0.0, 90.0);
    let polaris = cat.stars[star(cat, "Polaris")].pos - SUN_POS;
    assert!(polaris.angle_between(ncp).to_degrees() < 1.0);
    assert!((ncp.z.asin().to_degrees() - 27.128).abs() < 0.01);
    // coordenadas galácticas conhecidas
    for (name, l, b) in [("Deneb", 84.28, 2.00), ("Vega", 67.45, 19.24), ("Canopus", 261.21, -25.29), ("Antares", 351.95, 15.06)] {
        let (gl, gb) = galactic(cat, star(cat, name));
        assert!((gl - l).abs() < 0.05 && (gb - b).abs() < 0.05, "{name}: l={gl} b={gb}");
    }
    // as estrelas brilhantes de Sagitário ficam para o lado do centro galáctico (+X)
    let kaus = cat.stars[star(cat, "Kaus Australis")].pos - SUN_POS;
    assert!(kaus.normalize().x > 0.95);
}

#[test]
fn cache_roundtrip_on_disk() {
    let Some(cat) = catalog() else { return };
    let path: PathBuf = find_hyg_file().unwrap();
    let dir = std::env::temp_dir().join(format!("sv-catalog-test-{}", std::process::id()));
    let cache = dir.join("sub").join("hyg.bin");
    // 1ª carga grava o cache (criando diretórios); 2ª lê dele; ambas idênticas à conversão direta
    for pass in 0..2 {
        let c = load_hyg_with_cache(&path, Some(&cache)).unwrap();
        assert!(cache.is_file());
        assert!(c.stars == cat.stars, "estrelas diferentes na passada {pass}");
        assert!(c.names == cat.names, "nomes diferentes na passada {pass}");
    }
    // cache corrompido é ignorado e regravado
    let good = std::fs::read(&cache).unwrap();
    std::fs::write(&cache, &good[..good.len() / 2]).unwrap();
    let c = load_hyg_with_cache(&path, Some(&cache)).unwrap();
    assert!(c.stars == cat.stars && c.names == cat.names);
    assert_eq!(std::fs::read(&cache).unwrap(), good);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn constellations_with_real_catalog() {
    use sv_catalog::{Constellations, FigurePoint};
    let Some(cat) = catalog() else { return };
    let c = Constellations::load(cat).unwrap();
    let points: usize = c.list.iter().map(|k| k.figure_points().len()).sum();
    eprintln!("figuras: {points} vértices, {} sem estrela, casamento até {:.3}°", c.unmatched, c.max_match_deg);
    for k in &c.list {
        for p in k.figure_points() {
            if let FigurePoint::Dir(d) = p {
                eprintln!("  {} sem estrela: {d:?}", k.abbr);
            }
        }
    }
    assert!(c.unmatched <= 12, "{} vértices sem estrela", c.unmatched);
    assert!(c.max_match_deg < 0.01, "{}", c.max_match_deg);
    // As figuras ligam as estrelas certas.
    let ori = &c.list[c.index_of("Ori").unwrap()];
    let pts = ori.figure_points();
    for name in ["Betelgeuse", "Rigel", "Bellatrix", "Alnitak", "Alnilam", "Mintaka", "Saiph"] {
        assert!(pts.contains(&FigurePoint::Star(star(cat, name) as u32)), "{name} fora da figura de Órion");
    }
    let cru = &c.list[c.index_of("Cru").unwrap()];
    assert!(cru.figure_points().contains(&FigurePoint::Star(star(cat, "Acrux") as u32)));
    // Região de cada estrela brilhante = constelação do HYG.
    let (mut total, mut wrong) = (0, Vec::new());
    for (i, n) in cat.names.iter().enumerate().skip(1) {
        if n.mag > 6.0 || n.con.is_empty() {
            continue;
        }
        total += 1;
        let got = c.at(cat.stars[i].pos - SUN_POS).map(|k| c.list[k].abbr);
        if got != Some(n.con) {
            wrong.push((n.display_name(), n.con, got));
        }
    }
    // ρ Aql discorda de verdade: o movimento próprio a levou para o Delfim em 1992.
    eprintln!("regiões: {} de {total} estrelas até V=6 discordam do HYG: {:?}", wrong.len(), &wrong[..wrong.len().min(10)]);
    assert!(wrong.len() * 1000 <= total, "{} de {total}", wrong.len());
}
