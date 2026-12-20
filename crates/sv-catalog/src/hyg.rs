//! Leitura do CSV do HYG v4.1 e conversão de cada linha em [`Star`] + [`StarNames`].

use std::io::Read;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use glam::DVec3;
use sv_core::frame::{equatorial_to_world, SUN_POS};
use sv_core::photometry::lum_v_from_abs_mag;
use sv_core::stellar::{bolometric_correction_v, radius_from_lum_teff, teff_from_bv, M_BOL_SUN, TEFF_SUN};
use sv_core::{Star, StarKind};

use crate::spect::{kind_from_hr, main_sequence_teff, parse_spect, WD_MAX_RADIUS};
use crate::{intern_constellation, Catalog, StarNames, Unplaced};

/// Entradas com `dist` ≥ este valor não têm paralaxe válida (o HYG grava 100000).
pub const INVALID_DIST_PC: f64 = 100_000.0;

/// Raio típico de anã branca (R☉), ≈ 0.6 M☉.
pub const WD_TYPICAL_RADIUS: f64 = 0.0125;
/// Faixa em que o raio de Stefan–Boltzmann de uma anã branca é aceito.
const WD_RADIUS_RANGE: (f64, f64) = (0.003, WD_MAX_RADIUS);
/// Menor raio de uma estrela que não é anã branca (limite da queima de hidrogênio ≈ 0.08 R☉).
const MIN_STAR_RADIUS: f64 = 0.08;
/// Maior raio aceito (as maiores supergigantes conhecidas têm ~1500 R☉).
const MAX_STAR_RADIUS: f64 = 1500.0;
/// Faixa de raio de anãs marrons (≈ raio de Júpiter, quase independente da massa).
const BD_RADIUS_RANGE: (f64, f64) = (0.08, 0.15);

/// Uma linha do HYG, só com as colunas usadas. Campos de texto vazios = ausentes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HygRow<'a> {
    pub id: u32,
    pub hip: Option<u32>,
    pub hd: Option<u32>,
    pub hr: Option<u32>,
    pub gl: &'a str,
    pub bf: &'a str,
    pub proper: &'a str,
    /// Distância (pc); ≥ 100000 = desconhecida.
    pub dist: f64,
    /// Magnitude aparente V.
    pub mag: Option<f64>,
    /// Magnitude absoluta V.
    pub absmag: Option<f64>,
    pub spect: &'a str,
    /// Índice de cor B−V.
    pub ci: Option<f64>,
    /// Posição cartesiana equatorial (pc).
    pub xyz: Option<[f64; 3]>,
    /// Ascensão reta e declinação (rad), usadas se `xyz` faltar ou for incoerente com `dist`.
    pub radec: Option<[f64; 2]>,
    pub con: &'a str,
    /// Extinção A_V (mag) a remover na conversão (0 = magnitudes como observadas).
    pub av: f64,
}

impl Default for HygRow<'_> {
    fn default() -> Self {
        HygRow {
            id: 0,
            hip: None,
            hd: None,
            hr: None,
            gl: "",
            bf: "",
            proper: "",
            dist: 0.0,
            mag: None,
            absmag: None,
            spect: "",
            ci: None,
            xyz: None,
            radec: None,
            con: "",
            av: 0.0,
        }
    }
}

/// BC_V de anãs frias (Teff < 4450 K), por Teff decrescente. Valores de Pecaut & Mamajek
/// (2013), conferidos com estrelas de raio interferométrico (61 Cyg B, GJ 411, Barnard, Proxima).
const COOL_DWARF_BC: &[(f64, f64)] = &[
    (4050.0, -0.95),
    (3850.0, -1.25),
    (3660.0, -1.45),
    (3560.0, -1.60),
    (3430.0, -1.95),
    (3210.0, -2.50),
    (3060.0, -3.30),
    (2810.0, -4.40),
    (2680.0, -5.00),
    (2570.0, -5.60),
    (2380.0, -5.80),
];
const COOL_DWARF_BC_START: f64 = 4450.0;

/// Correção bolométrica BC_V usada para o raio. É a de `sv_core::stellar` (Flower 1996), exceto
/// para anãs com Teff < 4450 K: a relação de Flower é única para todas as classes de
/// luminosidade e, no extremo frio, segue as gigantes — a 3210 K (anã M4) ela dá −3.6 contra
/// ≈ −2.5 real, inflando o raio em ~65%. Ali usa-se a tabela de anãs, emendada em Flower a 4450 K.
pub fn bolometric_correction(teff: f64, kind: StarKind) -> f64 {
    let dwarf = matches!(kind, StarKind::MainSequence | StarKind::BrownDwarf);
    if !dwarf || teff >= COOL_DWARF_BC_START {
        return bolometric_correction_v(teff);
    }
    let (mut t0, mut b0) = (COOL_DWARF_BC_START, bolometric_correction_v(COOL_DWARF_BC_START));
    for &(t1, b1) in COOL_DWARF_BC {
        if teff >= t1 {
            return b0 + (b1 - b0) * (t0.ln() - teff.ln()) / (t0.ln() - t1.ln());
        }
        (t0, b0) = (t1, b1);
    }
    b0
}

/// O Sol: exatamente em `SUN_POS`, 1 L☉V, 5772 K, 1 R☉.
pub(crate) fn sun_entry(row: Option<&HygRow>) -> (Star, StarNames) {
    let star = Star {
        pos: SUN_POS,
        lum_v: 1.0,
        teff: TEFF_SUN as f32,
        radius_rsun: 1.0,
        kind: StarKind::MainSequence,
        catalog_index: 0,
    };
    let names = StarNames {
        hyg_id: 0,
        proper: "Sol".to_owned(),
        spect: "G2V".to_owned(),
        mag: row.and_then(|r| r.mag).unwrap_or(-26.74) as f32,
        dist_pc: 0.0,
        ..StarNames::default()
    };
    (star, names)
}

/// Razão extinção/avermelhamento R_V = A_V / E(B−V) do meio interestelar difuso (Cardelli et al. 1989).
pub const R_V: f64 = 3.1;

/// Converte uma linha em estrela + nomes. `None` se a entrada não tem distância ou brilho
/// utilizáveis. O Sol (`id == 0`) recebe os valores exatos. `catalog_index` sai 0: quem chama
/// preenche com a posição final no catálogo. Com `row.av` > 0 a estrela é desavermelhada:
/// M_V −= A_V e B−V −= A_V/[`R_V`] antes de derivar luminosidade, Teff e raio.
pub fn convert_row(row: &HygRow) -> Option<(Star, StarNames)> {
    if row.id == 0 {
        return Some(sun_entry(Some(row)));
    }
    let dist = row.dist;
    if !(dist > 0.0 && dist < INVALID_DIST_PC) {
        return None;
    }
    // Posição: direção dos x,y,z do catálogo, na distância `dist`. No HYG |x,y,z| difere de
    // `dist` em até 0.15% (paralaxes de fontes diferentes); `mag`/`absmag` são coerentes com
    // `dist`, então é ela que fixa o raio — a magnitude aparente vista do Sol reproduz a do
    // catálogo. Se x,y,z faltarem ou destoarem (> 1%), a direção vem de ra/dec.
    let from_xyz = row.xyz.map(DVec3::from_array).and_then(|p| {
        let r = p.length();
        (r.is_finite() && (r - dist).abs() <= 1e-2 * dist).then(|| p * (dist / r))
    });
    let eq = match from_xyz {
        Some(p) => p,
        None => {
            let [ra, dec] = row.radec?;
            let p = DVec3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()) * dist;
            if !p.is_finite() {
                return None;
            }
            p
        }
    };
    let pos = equatorial_to_world(eq);

    // Brilho: magnitude absoluta (observada) do catálogo, ou da aparente + distância.
    let absmag_obs = match (row.absmag, row.mag) {
        (Some(m), _) if m.is_finite() => m,
        (_, Some(m)) if m.is_finite() => m - 5.0 * (dist / 10.0).log10(),
        _ => return None,
    };
    let av = if row.av.is_finite() { row.av } else { 0.0 };
    let ci = row.ci.filter(|c| c.is_finite());
    let (lum_v, teff, radius, kind) = physical(absmag_obs - av, row.spect, ci.map(|c| c - av / R_V))?;
    let star = Star { pos, lum_v, teff, radius_rsun: radius, kind, catalog_index: 0 };
    let names = StarNames {
        hyg_id: row.id,
        proper: unquote(row.proper),
        bf: unquote(row.bf),
        hip: row.hip,
        hd: row.hd,
        hr: row.hr,
        gliese: unquote(row.gl),
        con: intern_constellation(row.con),
        spect: unquote(row.spect),
        mag: row.mag.unwrap_or_else(|| absmag_obs + 5.0 * (dist / 10.0).log10()) as f32,
        ci: ci.map(|c| c as f32),
        dist_pc: dist,
        dist_estimated: false,
    };
    Some((star, names))
}

/// Luminosidade V (L☉), Teff (K), raio (R☉) e tipo a partir da magnitude absoluta V e do B−V
/// INTRÍNSECOS e do tipo espectral. `None` se o brilho não for utilizável.
pub(crate) fn physical(absmag: f64, spect: &str, ci: Option<f64>) -> Option<(f32, f32, f32, StarKind)> {
    let lum_v = lum_v_from_abs_mag(absmag) as f32;
    if !(lum_v.is_finite() && lum_v > 0.0) {
        return None;
    }

    let sp = parse_spect(spect);
    let teff = if sp.white_dwarf {
        // o índice de temperatura do tipo espectral é a própria definição de Teff
        sp.teff.or(ci.map(teff_from_bv)).unwrap_or(10_000.0)
    } else if let (true, Some(t)) = (sp.cool_with_subclass, sp.teff) {
        // classe M com subclasse: B−V satura, a subclasse é melhor termômetro
        t
    } else if let Some(c) = ci {
        teff_from_bv(c)
    } else if let Some(t) = sp.teff {
        t
    } else if absmag > 2.5 {
        // sem cor nem tipo: supõe sequência principal
        main_sequence_teff(absmag)
    } else {
        5000.0
    }
    .clamp(500.0, 200_000.0);

    let kind = sp.kind.unwrap_or_else(|| kind_from_hr(teff, absmag));
    let lum_bol = 10f64.powf(-0.4 * (absmag + bolometric_correction(teff, kind) - M_BOL_SUN));
    let sb = radius_from_lum_teff(lum_bol, teff);
    let in_range = |r: f64, (lo, hi): (f64, f64)| r.is_finite() && r >= lo && r <= hi;
    let radius = match kind {
        StarKind::WhiteDwarf if in_range(sb, WD_RADIUS_RANGE) => sb,
        StarKind::WhiteDwarf => WD_TYPICAL_RADIUS,
        StarKind::BrownDwarf if in_range(sb, BD_RADIUS_RANGE) => sb,
        StarKind::BrownDwarf => 0.1,
        _ if !sb.is_finite() => 1.0,
        // dados ruins (paralaxe ou cor): fica nos limites do que existe
        _ => sb.clamp(MIN_STAR_RADIUS, MAX_STAR_RADIUS),
    };
    Some((lum_v, teff as f32, radius as f32, kind))
}

/// Estrela do HYG sem paralaxe útil (`dist` ≥ 100000: paralaxe ausente ou < ~1 mas): só a
/// direção e a fotometria são conhecidas. `None` sem magnitude V ou sem direção.
pub fn unplaced_row(row: &HygRow) -> Option<Unplaced> {
    let v = row.mag.filter(|m| m.is_finite())?;
    let from_xyz = row.xyz.map(DVec3::from_array).filter(|p| p.is_finite() && p.length() > 0.0);
    let dir_eq = match (from_xyz, row.radec) {
        (Some(p), _) => p.normalize(),
        (None, Some([ra, dec])) => DVec3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()),
        _ => return None,
    };
    if !dir_eq.is_finite() {
        return None;
    }
    let names = StarNames {
        hyg_id: row.id,
        proper: unquote(row.proper),
        bf: unquote(row.bf),
        hip: row.hip,
        hd: row.hd,
        hr: row.hr,
        gliese: unquote(row.gl),
        con: intern_constellation(row.con),
        spect: unquote(row.spect),
        mag: v as f32,
        ci: row.ci.filter(|c| c.is_finite()).map(|c| c as f32),
        dist_pc: 0.0,
        dist_estimated: true,
    };
    Some(Unplaced { dir_eq, names })
}

/// Texto de um campo: desfaz aspas duplicadas do CSV e limita a 255 bytes (limite do cache).
fn unquote(s: &str) -> String {
    let mut out = if s.contains("\"\"") { s.replace("\"\"", "\"") } else { s.to_owned() };
    if out.len() > 255 {
        let mut n = 255;
        while !out.is_char_boundary(n) {
            n -= 1;
        }
        out.truncate(n);
    }
    out
}

/// Divide uma linha CSV em campos (aspas opcionais; o conteúdo entre aspas pode ter vírgulas).
/// Os campos saem sem as aspas externas; aspas internas duplicadas ficam como estão.
fn split_fields<'a>(line: &'a str, out: &mut Vec<&'a str>) {
    out.clear();
    let b = line.as_bytes();
    let mut i = 0;
    loop {
        if i < b.len() && b[i] == b'"' {
            let start = i + 1;
            let mut j = start;
            loop {
                match b[j..].iter().position(|&c| c == b'"') {
                    None => {
                        j = b.len();
                        break;
                    }
                    Some(p) => {
                        j += p;
                        if j + 1 < b.len() && b[j + 1] == b'"' {
                            j += 2; // aspas duplicadas dentro do campo
                        } else {
                            break;
                        }
                    }
                }
            }
            out.push(&line[start..j]);
            // avança até a próxima vírgula
            i = match b[j.min(b.len())..].iter().position(|&c| c == b',') {
                Some(p) => j + p + 1,
                None => return,
            };
        } else {
            match b[i..].iter().position(|&c| c == b',') {
                Some(p) => {
                    out.push(&line[i..i + p]);
                    i += p + 1;
                }
                None => {
                    out.push(&line[i..]);
                    return;
                }
            }
        }
    }
}

/// Índices das colunas usadas, localizadas pelo cabeçalho.
struct Columns {
    id: usize,
    hip: usize,
    hd: usize,
    hr: usize,
    gl: usize,
    bf: usize,
    proper: usize,
    dist: usize,
    mag: usize,
    absmag: usize,
    spect: usize,
    ci: usize,
    x: usize,
    y: usize,
    z: usize,
    rarad: Option<usize>,
    decrad: Option<usize>,
    con: usize,
    /// Maior índice obrigatório + 1.
    min_fields: usize,
}

impl Columns {
    fn from_header(header: &str) -> Result<Columns> {
        let mut names = Vec::new();
        split_fields(header, &mut names);
        let opt = |name: &str| names.iter().position(|n| n.trim().eq_ignore_ascii_case(name));
        let req = |name: &str| opt(name).ok_or_else(|| anyhow!("coluna \"{name}\" ausente no cabeçalho"));
        let mut c = Columns {
            id: req("id")?,
            hip: req("hip")?,
            hd: req("hd")?,
            hr: req("hr")?,
            gl: req("gl")?,
            bf: req("bf")?,
            proper: req("proper")?,
            dist: req("dist")?,
            mag: req("mag")?,
            absmag: req("absmag")?,
            spect: req("spect")?,
            ci: req("ci")?,
            x: req("x")?,
            y: req("y")?,
            z: req("z")?,
            rarad: opt("rarad"),
            decrad: opt("decrad"),
            con: req("con")?,
            min_fields: 0,
        };
        c.min_fields = 1 + [
            c.id, c.hip, c.hd, c.hr, c.gl, c.bf, c.proper, c.dist, c.mag, c.absmag, c.spect, c.ci, c.x, c.y, c.z,
            c.con,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Ok(c)
    }

    fn row<'a>(&self, f: &[&'a str]) -> Option<HygRow<'a>> {
        if f.len() < self.min_fields {
            return None;
        }
        let num = |i: usize| f[i].trim().parse::<f64>().ok().filter(|v| v.is_finite());
        let int = |i: usize| f[i].trim().parse::<u32>().ok();
        let cat_id = |i: usize| int(i).filter(|&v| v != 0);
        let at = |i: Option<usize>| i.and_then(|i| f.get(i)).and_then(|s| s.trim().parse::<f64>().ok());
        Some(HygRow {
            id: int(self.id)?,
            hip: cat_id(self.hip),
            hd: cat_id(self.hd),
            hr: cat_id(self.hr),
            gl: f[self.gl].trim(),
            bf: f[self.bf].trim(),
            proper: f[self.proper].trim(),
            dist: num(self.dist)?,
            mag: num(self.mag),
            absmag: num(self.absmag),
            spect: f[self.spect].trim(),
            ci: num(self.ci),
            xyz: match (num(self.x), num(self.y), num(self.z)) {
                (Some(x), Some(y), Some(z)) => Some([x, y, z]),
                _ => None,
            },
            radec: match (at(self.rarad), at(self.decrad)) {
                (Some(ra), Some(dec)) => Some([ra, dec]),
                _ => None,
            },
            con: f[self.con].trim(),
            av: 0.0,
        })
    }
}

/// Lê o arquivo inteiro, descomprimindo se for gzip (detectado pelos bytes mágicos).
fn read_source(path: &Path) -> Result<String> {
    let raw = std::fs::read(path).with_context(|| format!("lendo {}", path.display()))?;
    let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::with_capacity(raw.len() * 3);
        flate2::read::MultiGzDecoder::new(&raw[..])
            .read_to_end(&mut out)
            .with_context(|| format!("descomprimindo {}", path.display()))?;
        out
    } else {
        raw
    };
    String::from_utf8(bytes).map_err(|e| anyhow!("{}: não é UTF-8 ({e})", path.display()))
}

/// Lê e converte um arquivo do HYG (`.csv` ou `.csv.gz`).
pub(crate) fn parse_file(path: &Path) -> Result<Catalog> {
    let text = read_source(path)?;
    parse_csv(&text).with_context(|| format!("HYG {}", path.display()))
}

/// Converte o texto CSV completo. O Sol é sempre a entrada 0 (sintetizado se o arquivo não o
/// trouxer); as demais ficam na ordem do arquivo.
pub fn parse_csv(text: &str) -> Result<Catalog> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.lines();
    let header = lines.next().ok_or_else(|| anyhow!("arquivo vazio"))?;
    let cols = Columns::from_header(header)?;

    let estimate = text.len() / 280 + 16;
    let mut stars: Vec<Star> = Vec::with_capacity(estimate);
    let mut names: Vec<StarNames> = Vec::with_capacity(estimate);
    let (sun, sun_names) = sun_entry(None);
    stars.push(sun);
    names.push(sun_names);

    let mut unplaced: Vec<Unplaced> = Vec::new();
    let mut fields: Vec<&str> = Vec::with_capacity(48);
    let (mut rows, mut malformed, mut no_distance, mut unusable) = (0usize, 0usize, 0usize, 0usize);
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        rows += 1;
        split_fields(line, &mut fields);
        let Some(row) = cols.row(&fields) else {
            malformed += 1;
            continue;
        };
        if row.id == 0 {
            let (s, n) = sun_entry(Some(&row));
            stars[0] = s;
            names[0] = n;
            continue;
        }
        match convert_row(&row) {
            Some((mut star, n)) => {
                star.catalog_index = stars.len() as u32;
                stars.push(star);
                names.push(n);
            }
            None if !(row.dist > 0.0 && row.dist < INVALID_DIST_PC) => match unplaced_row(&row) {
                Some(u) => unplaced.push(u),
                None => no_distance += 1,
            },
            None => unusable += 1,
        }
    }
    if rows == 0 {
        bail!("nenhuma linha de dados");
    }
    if malformed * 10 > rows {
        bail!("{malformed} de {rows} linhas malformadas: não parece um CSV do HYG");
    }
    log::info!(
        "HYG: {rows} linhas -> {} estrelas + {} sem paralaxe útil ({no_distance} sem distância nem V, {unusable} sem brilho/posição, {malformed} malformadas)",
        stars.len(),
        unplaced.len()
    );
    Ok(Catalog { stars, names, unplaced, ..Catalog::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitter() {
        let mut f = Vec::new();
        split_fields(r#"1,"",abc,"9Alp CMa","a,b","say ""hi""",,x"#, &mut f);
        assert_eq!(f, vec!["1", "", "abc", "9Alp CMa", "a,b", r#"say ""hi"""#, "", "x"]);
        split_fields("", &mut f);
        assert_eq!(f, vec![""]);
        split_fields(r#"a,"unterminated"#, &mut f);
        assert_eq!(f, vec!["a", "unterminated"]);
        split_fields(r#""q","#, &mut f);
        assert_eq!(f, vec!["q", ""]);
        assert_eq!(unquote(r#"say ""hi"""#), r#"say "hi""#);
    }

    #[test]
    fn sun_is_exact() {
        let (s, n) = convert_row(&HygRow { id: 0, mag: Some(-26.7), absmag: Some(4.85), ..HygRow::default() }).unwrap();
        assert_eq!(s.pos, SUN_POS);
        assert_eq!((s.lum_v, s.teff, s.radius_rsun, s.kind), (1.0, 5772.0, 1.0, StarKind::MainSequence));
        assert_eq!(n.display_name(), "Sol");
    }

    #[test]
    fn rejects_bad_distance() {
        let base = HygRow { id: 5, absmag: Some(1.0), xyz: Some([1.0, 0.0, 0.0]), ..HygRow::default() };
        assert!(convert_row(&HygRow { dist: 100000.0, xyz: Some([1e5, 0.0, 0.0]), ..base }).is_none());
        assert!(convert_row(&HygRow { dist: 0.0, ..base }).is_none());
        assert!(convert_row(&HygRow { dist: -3.0, ..base }).is_none());
        assert!(convert_row(&HygRow { dist: f64::NAN, ..base }).is_none());
        assert!(convert_row(&HygRow { dist: 1.0, ..base }).is_some());
        // sem brilho
        assert!(convert_row(&HygRow { dist: 1.0, absmag: None, ..base }).is_none());
    }

    #[test]
    fn position_fallback_to_radec() {
        // xyz incoerente com dist -> usa ra/dec
        let row = HygRow {
            id: 7,
            dist: 10.0,
            absmag: Some(4.83),
            ci: Some(0.65),
            xyz: Some([0.0, 0.0, 0.0]),
            radec: Some([0.0, std::f64::consts::FRAC_PI_2]),
            ..HygRow::default()
        };
        let (s, _) = convert_row(&row).unwrap();
        let expect = equatorial_to_world(DVec3::new(0.0, 0.0, 10.0));
        assert!((s.pos - expect).length() < 1e-9);
        assert!(convert_row(&HygRow { radec: None, ..row }).is_none());
    }

    #[test]
    fn white_dwarf_and_absurd_radii() {
        // Sirius B: DA2, M_V = 11.18
        let (s, _) =
            convert_row(&HygRow { id: 1, dist: 2.64, absmag: Some(11.18), spect: "DA2", xyz: Some([2.64, 0.0, 0.0]), ..HygRow::default() })
                .unwrap();
        assert_eq!(s.kind, StarKind::WhiteDwarf);
        assert!((s.teff - 25200.0).abs() < 1.0);
        assert!(s.radius_rsun > 0.004 && s.radius_rsun < 0.02, "{}", s.radius_rsun);
        // anã branca com fotometria absurda -> raio típico
        let (s, _) =
            convert_row(&HygRow { id: 2, dist: 50.0, absmag: Some(2.0), spect: "DA", xyz: Some([50.0, 0.0, 0.0]), ..HygRow::default() })
                .unwrap();
        assert_eq!(s.radius_rsun, WD_TYPICAL_RADIUS as f32);
        // anã branca sem tipo espectral: reconhecida pela posição no diagrama HR
        let (s, _) =
            convert_row(&HygRow { id: 3, dist: 5.0, absmag: Some(13.0), ci: Some(0.2), xyz: Some([5.0, 0.0, 0.0]), ..HygRow::default() })
                .unwrap();
        assert_eq!(s.kind, StarKind::WhiteDwarf);
        assert!(s.radius_rsun < 0.03);
        // "supergigante" de paralaxe ruim: raio limitado
        let (s, _) = convert_row(&HygRow {
            id: 4,
            dist: 90000.0,
            absmag: Some(-14.0),
            ci: Some(1.9),
            xyz: Some([90000.0, 0.0, 0.0]),
            ..HygRow::default()
        })
        .unwrap();
        assert_eq!(s.radius_rsun, MAX_STAR_RADIUS as f32);
        assert_eq!(s.kind, StarKind::Supergiant);
    }

    #[test]
    fn cool_dwarf_bc() {
        // contínua na emenda e igual a Flower fora do domínio das anãs frias
        let j = bolometric_correction_v(COOL_DWARF_BC_START);
        assert!((j + 0.62).abs() < 0.15, "Flower(4450) = {j}");
        assert!((bolometric_correction(4449.9, StarKind::MainSequence) - j).abs() < 1e-3);
        assert_eq!(bolometric_correction(3500.0, StarKind::Giant), bolometric_correction_v(3500.0));
        assert_eq!(bolometric_correction(6000.0, StarKind::MainSequence), bolometric_correction_v(6000.0));
        assert!((bolometric_correction(3210.0, StarKind::MainSequence) + 2.5).abs() < 1e-9);
        assert_eq!(bolometric_correction(1500.0, StarKind::MainSequence), -5.8);
        let mut prev = j;
        for t in (2400..4450).rev().step_by(50) {
            let b = bolometric_correction(t as f64, StarKind::MainSequence);
            assert!(b <= prev + 1e-12, "não monotônica em {t}: {b} > {prev}");
            prev = b;
        }
        // Barnard: M_V 13.235, 3210 K -> ~0.19 R☉
        let (s, _) = convert_row(&HygRow {
            id: 1,
            dist: 1.8238,
            absmag: Some(13.235),
            spect: "sdM4",
            ci: Some(1.57),
            xyz: Some([-0.017373, -1.816613, 0.149123]),
            ..HygRow::default()
        })
        .unwrap();
        assert_eq!(s.teff, 3210.0);
        assert!((s.radius_rsun - 0.19).abs() < 0.04, "{}", s.radius_rsun);
        // posição: direção de xyz, módulo = dist
        assert!(((s.pos - SUN_POS).length() - 1.8238).abs() < 1e-9);
    }

    const HEADER: &str = "id,hip,hd,hr,gl,bf,proper,ra,dec,dist,pmra,pmdec,rv,mag,absmag,spect,ci,x,y,z,rarad,decrad,con";

    #[test]
    fn csv_keeps_order_and_indices() {
        let csv = format!(
            "{HEADER}\n\
             5,5,,,\"\",\"\",\"\",0,0,10.0,0,0,0,5.0,5.0,K0V,0.81,10.0,0.0,0.0,0,0,Psc\n\
             6,6,,,\"\",\"\",\"\",0,0,100000.0,0,0,0,9.0,-11.0,,,100000.0,0.0,0.0,0,0,Psc\n\
             0,,,,\"\",\"\",Sol,0,0,0.0,0,0,0,-26.7,4.85,G2V,0.656,0.000005,0.0,0.0,0,0,\"\"\n\
             7,,48915,2491,Gl 244A,\"9Alp CMa\",Sirius,0,0,2.6371,0,0,0,-1.44,1.454,A0m...,0.009,-0.494323,2.476731,-0.758485,0,0,CMa\n"
        );
        let cat = parse_csv(&csv).unwrap();
        assert_eq!(cat.len(), 3);
        assert_eq!(cat.names[0].proper, "Sol");
        assert_eq!(cat.names[0].mag, -26.7);
        assert_eq!(cat.stars[0].pos, SUN_POS);
        assert_eq!(cat.names[1].hip, Some(5));
        assert_eq!(cat.names[2].proper, "Sirius");
        assert_eq!(cat.names[2].con, "CMa");
        assert_eq!(cat.names[2].bf, "9Alp CMa");
        for (i, s) in cat.stars.iter().enumerate() {
            assert_eq!(s.catalog_index as usize, i);
        }
        assert_eq!(cat.find("alp cma"), Some(2));
        assert_eq!(cat.find("HD 48915"), Some(2));
        assert_eq!(cat.find("gl 244a"), Some(2));
    }

    #[test]
    fn csv_without_sun_gets_one() {
        let csv = format!("{HEADER}\n5,5,,,,,,0,0,10.0,0,0,0,5.0,5.0,K0V,0.81,10.0,0.0,0.0,0,0,Psc\n");
        let cat = parse_csv(&csv).unwrap();
        assert_eq!(cat.len(), 2);
        assert_eq!(cat.names[0].display_name(), "Sol");
        assert_eq!(cat.stars[1].catalog_index, 1);
    }

    #[test]
    fn csv_errors() {
        assert!(parse_csv("").is_err());
        assert!(parse_csv("a,b,c\n1,2,3\n").is_err());
        assert!(parse_csv(&format!("{HEADER}\n")).is_err());
        assert!(parse_csv(&format!("{HEADER}\nlixo\nmais lixo\n")).is_err());
    }
}
