//! As 88 constelações: figuras (linhas entre estrelas reais do catálogo), limites oficiais da IAU
//! e consulta "em que constelação está esta direção". Dados do d3-celestial em
//! `data/constellations/` (ver o README de lá), embutidos no binário.
//!
//! Tudo é dado em direções de mundo (referencial galáctico) vistas do Sol, exceto os vértices das
//! figuras que casam com estrelas do catálogo: esses ficam presos à estrela, então a figura
//! acompanha as posições 3D reais quando a câmera se afasta do Sol. Os limites são, por
//! definição, regiões do céu visto da Terra: ficam no infinito, em qualquer ponto da galáxia.

use anyhow::{anyhow, Context, Result};
use glam::{DMat3, DVec3};
use serde_json::Value;
use sv_core::frame::{EQ_TO_GAL, SUN_POS};

use crate::{Catalog, CONSTELLATIONS};

const LINES_JSON: &str = include_str!("../../../data/constellations/constellations.lines.json");
const BOUNDS_JSON: &str = include_str!("../../../data/constellations/constellations.bounds.json");
const INFO_JSON: &str = include_str!("../../../data/constellations/constellations.json");

/// Nomes em português, na ordem de [`CONSTELLATIONS`].
pub const NAMES_PT: [&str; 88] = [
    "Andrômeda", "Máquina Pneumática", "Ave do Paraíso", "Aquário", "Águia", "Altar", "Áries", "Cocheiro",
    "Boieiro", "Buril", "Girafa", "Câncer", "Cães de Caça", "Cão Maior", "Cão Menor", "Capricórnio",
    "Quilha", "Cassiopeia", "Centauro", "Cefeu", "Baleia", "Camaleão", "Compasso", "Pomba",
    "Cabeleira de Berenice", "Coroa Austral", "Coroa Boreal", "Corvo", "Taça", "Cruzeiro do Sul", "Cisne", "Delfim",
    "Dourado", "Dragão", "Cavalo Menor", "Erídano", "Forno", "Gêmeos", "Grou", "Hércules",
    "Relógio", "Hidra", "Hidra Macho", "Índio", "Lagarto", "Leão", "Leão Menor", "Lebre",
    "Libra", "Lobo", "Lince", "Lira", "Mesa", "Microscópio", "Unicórnio", "Mosca",
    "Esquadro", "Oitante", "Ofiúco", "Órion", "Pavão", "Pégaso", "Perseu", "Fênix",
    "Pintor", "Peixes", "Peixe Austral", "Popa", "Bússola", "Retículo", "Flecha", "Sagitário",
    "Escorpião", "Escultor", "Escudo", "Serpente", "Sextante", "Touro", "Telescópio", "Triângulo",
    "Triângulo Austral", "Tucano", "Ursa Maior", "Ursa Menor", "Vela", "Virgem", "Peixe Voador", "Raposa",
];

/// Nome em português de uma constelação pela abreviação IAU (`"CMa"` → `"Cão Maior"`).
pub fn name_pt(abbr: &str) -> Option<&'static str> {
    CONSTELLATIONS.iter().position(|c| c.eq_ignore_ascii_case(abbr.trim())).map(|i| NAMES_PT[i])
}

/// Passo máximo (graus) ao interpolar os arcos dos limites.
const STEP_DEG: f64 = 1.0;
/// Distância angular máxima (graus) entre um vértice de figura e a estrela do catálogo casada (os
/// casamentos certos ficam abaixo de 0.02°; acima disso é outra estrela, mais fraca, perto de uma
/// que falta no catálogo).
pub const MATCH_TOL_DEG: f64 = 0.05;
/// Só estrelas até esta magnitude (vista da Terra) entram no casamento das figuras.
const MATCH_MAX_MAG: f32 = 7.5;

/// Vértice de uma figura.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FigurePoint {
    /// Estrela do catálogo (índice em `Catalog::stars`).
    Star(u32),
    /// Direção vista do Sol (unitária, mundo), para a estrela que não está no catálogo (sem
    /// paralaxe): fica no infinito.
    Dir(DVec3),
}

impl FigurePoint {
    /// Direção unitária da câmera em `cam` até o vértice.
    pub fn dir_from(&self, catalog: &Catalog, cam: DVec3) -> DVec3 {
        match *self {
            FigurePoint::Star(i) => (catalog.stars[i as usize].pos - cam).normalize_or(DVec3::X),
            FigurePoint::Dir(d) => d,
        }
    }
}

/// Uma parte fechada do limite de uma constelação (Serpens tem duas), com os arcos já
/// interpolados (passo ≤ 1°), em direções unitárias de mundo.
#[derive(Clone, Debug)]
pub struct Ring {
    pub points: Vec<DVec3>,
    /// Calota que contém o anel (e a região): centro unitário e cosseno do raio angular.
    cap_center: DVec3,
    cap_cos: f64,
}

#[derive(Clone, Debug)]
pub struct Constellation {
    /// Abreviação IAU ("Ori").
    pub abbr: &'static str,
    /// Nome em português ("Órion").
    pub name: &'static str,
    /// Nome latino oficial ("Orion").
    pub latin: String,
    /// Segmentos da figura (sem repetição).
    pub segments: Vec<[FigurePoint; 2]>,
    /// Limites (um anel por parte).
    pub rings: Vec<Ring>,
    /// Direção do rótulo (vista do Sol).
    pub label_dir: DVec3,
}

impl Constellation {
    /// Vértices distintos da figura.
    pub fn figure_points(&self) -> Vec<FigurePoint> {
        let mut v: Vec<FigurePoint> = Vec::new();
        for s in &self.segments {
            for p in s {
                if !v.contains(p) {
                    v.push(*p);
                }
            }
        }
        v
    }

    /// A direção (vista do Sol, unitária) está dentro dos limites?
    pub fn contains(&self, dir: DVec3) -> bool {
        self.rings.iter().any(|r| r.contains(dir))
    }
}

/// As 88 constelações, na ordem de [`CONSTELLATIONS`].
#[derive(Clone, Debug)]
pub struct Constellations {
    pub list: Vec<Constellation>,
    /// Limites sem repetição: cada trecho de fronteira entre duas constelações aparece uma vez,
    /// como polilinha de direções unitárias de mundo.
    pub boundary_arcs: Vec<Vec<DVec3>>,
    /// Vértices de figura sem estrela correspondente no catálogo (ficaram no infinito).
    pub unmatched: usize,
    /// Maior distância angular (graus) entre um vértice de figura e a estrela casada.
    pub max_match_deg: f64,
}

/// Direção de mundo de (RA, Dec) J2000 em graus.
fn radec_dir(ra_deg: f64, dec_deg: f64) -> DVec3 {
    let (ra, dec) = (ra_deg.to_radians(), dec_deg.to_radians());
    EQ_TO_GAL * DVec3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin())
}

/// Precessão IAU 1976 (Lieske 1977): equatorial J2000 → equador e equinócio médios de B1875.0.
fn precession_j2000_to_b1875() -> DMat3 {
    // B1875.0 = JD 2405889.25855; T em séculos julianos desde J2000.
    let t = (2_405_889.258_55 - 2_451_545.0) / 36_525.0;
    let arcsec = |x: f64| (x / 3600.0).to_radians();
    let zeta = arcsec(2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t);
    let z = arcsec(2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t);
    let theta = arcsec(2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t);
    // Rotações do sistema de eixos (passivas): R3(a) gira em torno de z, R2(a) em torno de y.
    let r3 = |a: f64| DMat3::from_cols(DVec3::new(a.cos(), -a.sin(), 0.0), DVec3::new(a.sin(), a.cos(), 0.0), DVec3::Z);
    let r2 = |a: f64| DMat3::from_cols(DVec3::new(a.cos(), 0.0, a.sin()), DVec3::Y, DVec3::new(-a.sin(), 0.0, a.cos()));
    r3(-z) * r2(theta) * r3(-zeta)
}

/// Conversões entre (RA, Dec) de B1875 em graus e direções de mundo.
struct B1875 {
    to_b: DMat3,
    from_b: DMat3,
}

impl B1875 {
    fn new() -> Self {
        let to_b = precession_j2000_to_b1875();
        B1875 { to_b, from_b: to_b.transpose() }
    }

    /// (RA, Dec) J2000 em graus → (RA ∈ [0, 360), Dec) B1875 em graus.
    fn radec(&self, ra: f64, dec: f64) -> (f64, f64) {
        let (r, d) = (ra.to_radians(), dec.to_radians());
        let v = self.to_b * DVec3::new(d.cos() * r.cos(), d.cos() * r.sin(), d.sin());
        (v.y.atan2(v.x).to_degrees().rem_euclid(360.0), v.z.clamp(-1.0, 1.0).asin().to_degrees())
    }

    /// (RA, Dec) B1875 em graus → direção de mundo.
    fn world(&self, ra: f64, dec: f64) -> DVec3 {
        let (r, d) = (ra.to_radians(), dec.to_radians());
        EQ_TO_GAL * (self.from_b * DVec3::new(d.cos() * r.cos(), d.cos() * r.sin(), d.sin()))
    }
}

/// Diferença de RA `b − a` levada a (−180, 180].
fn dra(a: f64, b: f64) -> f64 {
    let d = (b - a).rem_euclid(360.0);
    if d > 180.0 {
        d - 360.0
    } else {
        d
    }
}

/// Tolerância (graus) para decidir que uma aresta tem RA ou Dec constante em B1875: os vértices
/// do arquivo têm 4 casas decimais em J2000.
const EDGE_TOL_DEG: f64 = 0.01;

/// Uma aresta do limite em B1875.
#[derive(Clone, Copy, Debug)]
enum Edge {
    /// Dec constante: de `ra0` andando `len` graus (com sinal) em RA.
    Parallel { dec: f64, ra0: f64, len: f64 },
    /// RA constante, de `dec0` a `dec1`.
    Meridian { ra: f64, dec0: f64, dec1: f64 },
    /// Nem uma coisa nem outra (não deve acontecer): arco de círculo máximo.
    Other { a: (f64, f64), b: (f64, f64) },
}

fn classify(a: (f64, f64), b: (f64, f64)) -> Edge {
    let dr = dra(a.0, b.0);
    if (a.1 - b.1).abs() < EDGE_TOL_DEG {
        Edge::Parallel { dec: 0.5 * (a.1 + b.1), ra0: a.0, len: dr }
    } else if dr.abs() * a.1.to_radians().cos().max(b.1.to_radians().cos()) < EDGE_TOL_DEG {
        Edge::Meridian { ra: (a.0 + 0.5 * dr).rem_euclid(360.0), dec0: a.1, dec1: b.1 }
    } else {
        Edge::Other { a, b }
    }
}

/// Arestas de um anel em B1875 (o primeiro ponto repetido no fim). O arquivo traz alguns pontos
/// intermediários que não estão na fronteira original (perto do polo norte, onde o arco de
/// Dec +88° de Cefeu/Ursa Menor foi amostrado em linha reta): eles são pulados até o próximo
/// vértice que fecha uma aresta de RA ou Dec constante. Devolve as arestas e quantos pontos pulou.
fn ring_edges(pts: &[(f64, f64)]) -> (Vec<Edge>, usize) {
    let mut out = Vec::new();
    let mut skipped = 0;
    let mut i = 0;
    while i + 1 < pts.len() {
        let j = (i + 1..pts.len()).find(|&j| !matches!(classify(pts[i], pts[j]), Edge::Other { .. })).unwrap_or(i + 1);
        skipped += j - i - 1;
        out.push(classify(pts[i], pts[j]));
        i = j;
    }
    (out, skipped)
}

/// Pontos da aresta (incluindo as duas pontas), em direções de mundo, com passo ≤ `STEP_DEG`.
fn edge_points(b: &B1875, e: &Edge) -> Vec<DVec3> {
    match *e {
        Edge::Parallel { dec, ra0, len } => {
            let n = ((len.abs() * dec.to_radians().cos()) / STEP_DEG).ceil().max(1.0) as usize;
            (0..=n).map(|i| b.world(ra0 + len * i as f64 / n as f64, dec)).collect()
        }
        Edge::Meridian { ra, dec0, dec1 } => {
            let n = ((dec1 - dec0).abs() / STEP_DEG).ceil().max(1.0) as usize;
            (0..=n).map(|i| b.world(ra, dec0 + (dec1 - dec0) * i as f64 / n as f64)).collect()
        }
        Edge::Other { a, b: c } => {
            let (p, q) = (b.world(a.0, a.1), b.world(c.0, c.1));
            let ang = p.angle_between(q).to_degrees();
            let n = (ang / STEP_DEG).ceil().max(1.0) as usize;
            (0..=n).map(|i| slerp(p, q, i as f64 / n as f64)).collect()
        }
    }
}

fn slerp(p: DVec3, q: DVec3, t: f64) -> DVec3 {
    let ang = p.angle_between(q);
    if ang < 1e-12 {
        return p;
    }
    let s = ang.sin();
    (p * ((1.0 - t) * ang).sin() / s + q * (t * ang).sin() / s).normalize()
}

impl Ring {
    fn new(points: Vec<DVec3>) -> Self {
        let center = points.iter().fold(DVec3::ZERO, |a, p| a + *p).normalize_or(DVec3::X);
        let cap_cos = points.iter().map(|p| p.dot(center)).fold(1.0f64, f64::min) - 1e-9;
        Ring { points, cap_center: center, cap_cos }
    }

    /// Ponto dentro do anel. Número de voltas do anel em torno da direção `p`, medido pelos
    /// azimutes no plano tangente: ≠ 0 quando exatamente uma de `p`, `−p` está dentro. Como a
    /// calota que contém o anel é menor que um hemisfério, `−p` nunca está dentro se `p` está na
    /// calota.
    pub fn contains(&self, p: DVec3) -> bool {
        if p.dot(self.cap_center) < self.cap_cos {
            return false;
        }
        let e1 = p.any_orthonormal_vector();
        let e2 = p.cross(e1);
        let az = |v: &DVec3| v.dot(e2).atan2(v.dot(e1));
        let mut sum = 0.0;
        let mut prev = az(self.points.last().unwrap());
        for v in &self.points {
            let a = az(v);
            let mut d = a - prev;
            if d > std::f64::consts::PI {
                d -= std::f64::consts::TAU;
            } else if d < -std::f64::consts::PI {
                d += std::f64::consts::TAU;
            }
            sum += d;
            prev = a;
        }
        sum.abs() > std::f64::consts::PI
    }

    /// Raio angular (rad) da calota que contém o anel.
    pub fn cap_radius(&self) -> f64 {
        self.cap_cos.clamp(-1.0, 1.0).acos()
    }
}

/// Une intervalos [lo, hi] que se tocam ou se sobrepõem.
fn merge_intervals(mut v: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (lo, hi) in v {
        match out.last_mut() {
            Some(last) if lo <= last.1 + 1e-3 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Agrupa valores próximos (< `EDGE_TOL_DEG`) e devolve (valor médio, itens).
fn cluster<T>(mut v: Vec<(f64, T)>) -> Vec<(f64, Vec<T>)> {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64, Vec<T>)> = Vec::new(); // (soma, último, itens)
    for (k, item) in v {
        match out.last_mut() {
            Some((sum, last, items)) if k - *last < EDGE_TOL_DEG => {
                *sum += k;
                *last = k;
                items.push(item);
            }
            _ => out.push((k, k, vec![item])),
        }
    }
    out.into_iter().map(|(sum, _, items)| (sum / items.len() as f64, items)).collect()
}

/// Lista de anéis (cada um uma lista de [lon, lat]) de uma geometria Polygon/MultiPolygon.
fn polygon_rings(geom: &Value) -> Result<Vec<Vec<(f64, f64)>>> {
    let coords = &geom["coordinates"];
    let polys: Vec<&Value> = match geom["type"].as_str() {
        Some("Polygon") => vec![coords],
        Some("MultiPolygon") => coords.as_array().ok_or_else(|| anyhow!("MultiPolygon"))?.iter().collect(),
        t => return Err(anyhow!("geometria inesperada {t:?}")),
    };
    let mut out = Vec::new();
    for p in polys {
        // só o anel externo (os limites não têm buracos)
        let ring = p.get(0).and_then(Value::as_array).ok_or_else(|| anyhow!("anel"))?;
        out.push(lonlat_list(ring)?);
    }
    Ok(out)
}

fn lonlat_list(v: &[Value]) -> Result<Vec<(f64, f64)>> {
    v.iter()
        .map(|pt| {
            let a = pt.as_array().ok_or_else(|| anyhow!("ponto"))?;
            let x = a.first().and_then(Value::as_f64).ok_or_else(|| anyhow!("lon"))?;
            let y = a.get(1).and_then(Value::as_f64).ok_or_else(|| anyhow!("lat"))?;
            Ok((x, y))
        })
        .collect()
}

fn features(text: &str) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_str(text)?;
    match v.get("features") {
        Some(Value::Array(f)) => Ok(f.clone()),
        _ => Err(anyhow!("sem 'features'")),
    }
}

fn index_of(id: &str) -> Result<usize> {
    CONSTELLATIONS.iter().position(|c| *c == id).ok_or_else(|| anyhow!("constelação desconhecida {id}"))
}

/// Casamento dos vértices das figuras com o catálogo: estrelas até `MATCH_MAX_MAG` agrupadas
/// numa grade de direções para a busca não varrer o catálogo inteiro.
struct StarMatcher<'a> {
    catalog: &'a Catalog,
    /// Por célula (lat × lon de 2°): índices das estrelas.
    cells: Vec<Vec<u32>>,
}

const CELL_DEG: f64 = 2.0;
const N_LAT: usize = (180.0 / CELL_DEG) as usize;
const N_LON: usize = (360.0 / CELL_DEG) as usize;

fn cell_of(d: DVec3) -> (usize, usize) {
    let lat = d.z.clamp(-1.0, 1.0).asin().to_degrees();
    let lon = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
    (((lat + 90.0) / CELL_DEG).floor().clamp(0.0, (N_LAT - 1) as f64) as usize, ((lon / CELL_DEG) as usize).min(N_LON - 1))
}

impl<'a> StarMatcher<'a> {
    fn new(catalog: &'a Catalog) -> Self {
        let mut cells = vec![Vec::new(); N_LAT * N_LON];
        for (i, (s, n)) in catalog.stars.iter().zip(&catalog.names).enumerate() {
            if i == 0 || n.mag > MATCH_MAX_MAG {
                continue; // o Sol não tem direção
            }
            let (a, b) = cell_of((s.pos - SUN_POS).normalize());
            cells[a * N_LON + b].push(i as u32);
        }
        StarMatcher { catalog, cells }
    }

    /// Estrela mais próxima de `dir` (vista do Sol) e a distância angular em graus.
    fn nearest(&self, dir: DVec3) -> Option<(u32, f64)> {
        let (a, b) = cell_of(dir);
        let mut best: Option<(u32, f64)> = None;
        for ia in a.saturating_sub(1)..=(a + 1).min(N_LAT - 1) {
            // Perto dos polos a célula encolhe em longitude: varre a faixa inteira. Fora deles a
            // tolerância (0.05°) é menor que a largura de uma célula (2° · cos 80° = 0.35°).
            let lat_edge = (ia as f64 * CELL_DEG - 90.0).abs().max(((ia + 1) as f64 * CELL_DEG - 90.0).abs());
            let lons: Vec<usize> = if lat_edge > 80.0 {
                (0..N_LON).collect()
            } else {
                (0..3).map(|k| (b + N_LON + k - 1) % N_LON).collect()
            };
            for ib in lons {
                for &i in &self.cells[ia * N_LON + ib] {
                    let d = (self.catalog.stars[i as usize].pos - SUN_POS).normalize();
                    let ang = d.angle_between(dir).to_degrees();
                    if best.is_none_or(|(_, b)| ang < b) {
                        best = Some((i, ang));
                    }
                }
            }
        }
        best
    }
}

impl Constellations {
    /// Monta as constelações a partir dos dados embutidos, casando as figuras com `catalog`
    /// (vazio = todas as figuras no infinito).
    pub fn load(catalog: &Catalog) -> Result<Self> {
        let mut list: Vec<Constellation> = (0..88)
            .map(|i| Constellation {
                abbr: CONSTELLATIONS[i],
                name: NAMES_PT[i],
                latin: String::new(),
                segments: Vec::new(),
                rings: Vec::new(),
                label_dir: DVec3::X,
            })
            .collect();

        // Nomes latinos e rótulos.
        for f in features(INFO_JSON).context("constellations.json")? {
            let id = f["id"].as_str().unwrap_or_default();
            let i = index_of(id)?;
            list[i].latin = f["properties"]["name"].as_str().unwrap_or(id).to_owned();
            if let Some(c) = f["geometry"]["coordinates"].as_array() {
                if let (Some(lon), Some(lat)) = (c.first().and_then(Value::as_f64), c.get(1).and_then(Value::as_f64)) {
                    list[i].label_dir = radec_dir(lon, lat);
                }
            }
        }

        // Figuras.
        let matcher = StarMatcher::new(catalog);
        let mut unmatched = 0usize;
        let mut max_match_deg = 0.0f64;
        let mut point_of = |lon: f64, lat: f64| -> FigurePoint {
            let dir = radec_dir(lon, lat);
            match matcher.nearest(dir) {
                Some((i, ang)) if ang <= MATCH_TOL_DEG => {
                    max_match_deg = max_match_deg.max(ang);
                    FigurePoint::Star(i)
                }
                _ => {
                    unmatched += 1;
                    FigurePoint::Dir(dir)
                }
            }
        };
        for f in features(LINES_JSON).context("constellations.lines.json")? {
            let i = index_of(f["id"].as_str().unwrap_or_default())?;
            let strings = f["geometry"]["coordinates"].as_array().ok_or_else(|| anyhow!("linhas"))?;
            for s in strings {
                let pts: Vec<FigurePoint> = lonlat_list(s.as_array().ok_or_else(|| anyhow!("linha"))?)?
                    .into_iter()
                    .map(|(lon, lat)| point_of(lon, lat))
                    .collect();
                for w in pts.windows(2) {
                    let seg = [w[0], w[1]];
                    let dup = list[i].segments.iter().any(|t| (t[0] == seg[0] && t[1] == seg[1]) || (t[0] == seg[1] && t[1] == seg[0]));
                    if seg[0] != seg[1] && !dup {
                        list[i].segments.push(seg);
                    }
                }
            }
        }
        drop(point_of);

        // Limites: arestas classificadas em B1875.
        let b = B1875::new();
        let mut parallels: Vec<(f64, (f64, f64))> = Vec::new(); // (dec, [ra0, ra1] com ra0 < ra1)
        let mut meridians: Vec<(f64, (f64, f64))> = Vec::new(); // (ra, [dec0, dec1])
        let mut others: Vec<Edge> = Vec::new();
        for f in features(BOUNDS_JSON).context("constellations.bounds.json")? {
            let i = index_of(f["id"].as_str().unwrap_or_default())?;
            for ring in polygon_rings(&f["geometry"])? {
                let pts: Vec<(f64, f64)> = ring.iter().map(|&(lon, lat)| b.radec(lon, lat)).collect();
                let mut dirs: Vec<DVec3> = Vec::new();
                for e in ring_edges(&pts).0 {
                    let mut p = edge_points(&b, &e);
                    p.pop(); // a ponta final é o começo da próxima aresta
                    dirs.extend(p);
                    match e {
                        Edge::Parallel { dec, ra0, len } => {
                            let lo = (ra0 + len.min(0.0)).rem_euclid(360.0);
                            let hi = lo + len.abs();
                            if hi > 360.0 {
                                parallels.push((dec, (lo, 360.0)));
                                parallels.push((dec, (0.0, hi - 360.0)));
                            } else {
                                parallels.push((dec, (lo, hi)));
                            }
                        }
                        Edge::Meridian { ra, dec0, dec1 } => meridians.push((ra, (dec0.min(dec1), dec0.max(dec1)))),
                        Edge::Other { .. } => others.push(e),
                    }
                }
                list[i].rings.push(Ring::new(dirs));
            }
        }
        let mut boundary_arcs: Vec<Vec<DVec3>> = Vec::new();
        for (dec, ivs) in cluster(parallels) {
            for (lo, hi) in merge_intervals(ivs) {
                boundary_arcs.push(edge_points(&b, &Edge::Parallel { dec, ra0: lo, len: hi - lo }));
            }
        }
        for (ra, ivs) in cluster(meridians) {
            for (lo, hi) in merge_intervals(ivs) {
                boundary_arcs.push(edge_points(&b, &Edge::Meridian { ra, dec0: lo, dec1: hi }));
            }
        }
        for e in &others {
            boundary_arcs.push(edge_points(&b, e));
        }
        if !others.is_empty() {
            log::warn!("constelações: {} arestas de limite sem RA nem Dec constante em B1875", others.len());
        }
        if unmatched > 0 {
            log::info!("constelações: {unmatched} vértices de figura sem estrela no catálogo (ficam no infinito)");
        }
        Ok(Constellations { list, boundary_arcs, unmatched, max_match_deg })
    }

    /// Índice (em [`CONSTELLATIONS`]) da constelação que contém a direção `dir` vista do Sol.
    pub fn at(&self, dir: DVec3) -> Option<usize> {
        let d = dir.normalize_or_zero();
        if d == DVec3::ZERO {
            return None;
        }
        self.list.iter().position(|c| c.contains(d))
    }

    /// Índice pela abreviação IAU.
    pub fn index_of(&self, abbr: &str) -> Option<usize> {
        CONSTELLATIONS.iter().position(|c| c.eq_ignore_ascii_case(abbr.trim()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Constellations {
        Constellations::load(&Catalog::default()).unwrap()
    }

    #[test]
    fn names() {
        assert_eq!(name_pt("CMa"), Some("Cão Maior"));
        assert_eq!(name_pt("ori"), Some("Órion"));
        assert_eq!(name_pt("Xyz"), None);
    }

    #[test]
    fn precession_moves_the_pole() {
        // O polo de J2000 visto em B1875: a precessão em 125 anos é ~0.70° em declinação.
        let b = B1875::new();
        let (_, dec) = b.radec(0.0, 90.0);
        assert!((dec - (90.0 - 0.696)).abs() < 0.01, "dec = {dec}");
        // ida e volta
        let w = b.world(123.4, -45.6);
        let (ra, dec) = {
            let eq = EQ_TO_GAL.transpose() * w;
            (eq.y.atan2(eq.x).to_degrees().rem_euclid(360.0), eq.z.asin().to_degrees())
        };
        let (ra_b, dec_b) = b.radec(ra, dec);
        assert!((ra_b - 123.4).abs() < 1e-6 && (dec_b + 45.6).abs() < 1e-6, "{ra_b} {dec_b}");
    }

    #[test]
    fn boundaries_are_b1875_parallels_and_meridians() {
        let c = empty();
        assert_eq!(c.list.len(), 88);
        // Toda aresta dos limites é de RA ou Dec constante em B1875 (a precessão está certa).
        let b = B1875::new();
        let (mut n, mut skipped) = (0, 0);
        for f in features(BOUNDS_JSON).unwrap() {
            for ring in polygon_rings(&f["geometry"]).unwrap() {
                let pts: Vec<_> = ring.iter().map(|&(lon, lat)| b.radec(lon, lat)).collect();
                let (edges, s) = ring_edges(&pts);
                for e in &edges {
                    assert!(!matches!(e, Edge::Other { .. }), "{}: {e:?}", f["id"]);
                }
                n += edges.len();
                skipped += s;
            }
        }
        assert!(n > 1500, "{n}");
        // só os 3 pontos do arco de Dec +88° (em Cefeu e em Ursa Menor)
        assert_eq!(skipped, 6);
        assert_eq!(c.list.iter().map(|k| k.rings.len()).sum::<usize>(), 89); // Serpens em duas partes
        for k in &c.list {
            for r in &k.rings {
                assert!(r.cap_radius() < 80f64.to_radians(), "{} calota {}", k.abbr, r.cap_radius().to_degrees());
            }
        }
    }

    #[test]
    fn regions_partition_the_sky() {
        let c = empty();
        // Cada direção numa grade cai em exatamente uma constelação.
        let mut misses = 0;
        let n = 4000;
        for i in 0..n {
            // espiral de Fibonacci
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let phi = i as f64 * 2.399_963_229_728_653;
            let r = (1.0 - z * z).sqrt();
            let d = DVec3::new(r * phi.cos(), r * phi.sin(), z);
            let hits = c.list.iter().filter(|k| k.contains(d)).count();
            if hits != 1 {
                misses += 1;
            }
        }
        assert_eq!(misses, 0);
        // Rótulos dentro das próprias constelações (Serpens: o rótulo está numa das partes).
        for (i, k) in c.list.iter().enumerate() {
            assert_eq!(c.at(k.label_dir), Some(i), "rótulo de {}", k.abbr);
        }
    }

    #[test]
    fn boundary_arcs_are_unique() {
        let c = empty();
        // Comprimento total dos limites: soma dos perímetros / 2 (cada trecho separa duas).
        let len = |v: &[DVec3]| v.windows(2).map(|w| w[0].angle_between(w[1])).sum::<f64>();
        let arcs: f64 = c.boundary_arcs.iter().map(|a| len(a)).sum();
        let perims: f64 = c
            .list
            .iter()
            .flat_map(|k| &k.rings)
            .map(|r| {
                let mut p = r.points.clone();
                p.push(p[0]);
                len(&p)
            })
            .sum();
        let ratio = arcs / (0.5 * perims);
        assert!((ratio - 1.0).abs() < 0.01, "razão {ratio}");
    }
}
