//! Catálogo de estrelas reais (HYG Database v4.1) convertido para [`sv_core::Star`] em
//! coordenadas de mundo (pc, referencial galactocêntrico).
//!
//! * [`load_hyg`] lê `hygdata_v41.csv` ou `.csv.gz` e mantém um cache binário em
//!   `data/cache/hyg.bin` (invalidado por tamanho/mtime do CSV, pela versão do formato e por
//!   qualquer mudança no resultado da conversão, detectada por uma impressão digital).
//! * `Catalog::stars[i].catalog_index == i` e `Catalog::names[i]` descreve a mesma estrela.
//! * O Sol é sempre a estrela 0, exatamente em [`sv_core::frame::SUN_POS`].
//!
//! Regras de conversão (ver [`convert_row`]):
//! * posição: `x,y,z` equatoriais do catálogo → [`sv_core::frame::equatorial_to_world`];
//!   entradas sem distância válida (`dist` ≥ 100000 ou ≤ 0) vão para `unplaced` (se têm V);
//! * `lum_v` da magnitude absoluta;
//! * Teff de B−V ([`sv_core::stellar::teff_from_bv`]); exceções: classe M com subclasse explícita
//!   (o B−V satura; usa-se a escala de temperatura do tipo espectral) e anãs brancas com índice
//!   de temperatura no tipo ("DA2" → 50400/2 K). Sem B−V: tipo espectral; sem nada: sequência
//!   principal de mesma M_V;
//! * raio por Stefan–Boltzmann com a correção bolométrica de `sv_core::stellar`; anãs brancas e
//!   resultados absurdos recebem valores típicos/limites;
//! * [`sv_core::StarKind`] pela classe de luminosidade do tipo espectral ou, faltando, pela
//!   posição no diagrama HR ([`spect::kind_from_hr`]).
//!
//! * estrelas sem paralaxe útil (o HYG só dá distância até 990 pc, paralaxe ≥ ~1 mas) ficam em
//!   [`Catalog::unplaced`], com direção e fotometria, para quem tiver um modelo da galáxia
//!   estimar a distância ([`Catalog::place_unplaced`]);
//! * a conversão usa as magnitudes OBSERVADAS; [`Catalog::apply_extinction`] desavermelha com
//!   um modelo de poeira externo.
//!
//! Limitações conhecidas: distâncias são as do HYG (paralaxes do Hipparcos, ruins além de
//! algumas centenas de pc); sistemas múltiplos seguem o HYG.

mod cache;
pub mod constellations;
mod hyg;
pub mod spect;

use std::path::{Path, PathBuf};

use glam::DVec3;
use rayon::prelude::*;
use sv_core::frame::SUN_POS;
use sv_core::Star;

pub use constellations::{name_pt as constellation_name_pt, Constellation, Constellations, FigurePoint};
pub use hyg::{bolometric_correction, convert_row, parse_csv, unplaced_row, HygRow, INVALID_DIST_PC, R_V, WD_TYPICAL_RADIUS};

/// Nomes de arquivo procurados por [`find_hyg_file`], em ordem de preferência.
pub const HYG_FILE_NAMES: &[&str] = &["hygdata_v41.csv", "hygdata_v41.csv.gz"];

/// As 88 constelações (abreviações IAU, grafia do HYG).
pub const CONSTELLATIONS: [&str; 88] = [
    "And", "Ant", "Aps", "Aqr", "Aql", "Ara", "Ari", "Aur", "Boo", "Cae", "Cam", "Cnc", "CVn", "CMa", "CMi", "Cap",
    "Car", "Cas", "Cen", "Cep", "Cet", "Cha", "Cir", "Col", "Com", "CrA", "CrB", "Crv", "Crt", "Cru", "Cyg", "Del",
    "Dor", "Dra", "Equ", "Eri", "For", "Gem", "Gru", "Her", "Hor", "Hya", "Hyi", "Ind", "Lac", "Leo", "LMi", "Lep",
    "Lib", "Lup", "Lyn", "Lyr", "Men", "Mic", "Mon", "Mus", "Nor", "Oct", "Oph", "Ori", "Pav", "Peg", "Per", "Phe",
    "Pic", "Psc", "PsA", "Pup", "Pyx", "Ret", "Sge", "Sgr", "Sco", "Scl", "Sct", "Ser", "Sex", "Tau", "Tel", "Tri",
    "TrA", "Tuc", "UMa", "UMi", "Vel", "Vir", "Vol", "Vul",
];

/// Abreviação canônica (`&'static`) de uma constelação; `""` se vazia ou desconhecida.
pub fn intern_constellation(abbr: &str) -> &'static str {
    constellation_from_code(constellation_code(abbr))
}

/// Código de 1 byte usado no cache: 0 = nenhuma, 1..=88 = índice + 1 em [`CONSTELLATIONS`].
pub(crate) fn constellation_code(abbr: &str) -> u8 {
    let abbr = abbr.trim();
    CONSTELLATIONS.iter().position(|c| c.eq_ignore_ascii_case(abbr)).map_or(0, |i| i as u8 + 1)
}

pub(crate) fn constellation_from_code(code: u8) -> &'static str {
    match code {
        0 => "",
        c => CONSTELLATIONS.get(c as usize - 1).copied().unwrap_or(""),
    }
}

/// Identificações e dados originais de uma estrela do catálogo.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StarNames {
    /// `id` da linha no HYG (0 = Sol).
    pub hyg_id: u32,
    /// Nome próprio (IAU), ex. "Sirius". Vazio se não houver.
    pub proper: String,
    /// Designação Bayer/Flamsteed do HYG, ex. "9Alp CMa". Vazia se não houver.
    pub bf: String,
    /// Número no Hipparcos.
    pub hip: Option<u32>,
    /// Número no Henry Draper.
    pub hd: Option<u32>,
    /// Número no Harvard Revised / Yale Bright Star Catalog.
    pub hr: Option<u32>,
    /// Designação do catálogo Gliese, ex. "Gl 244A". Vazia se não houver.
    pub gliese: String,
    /// Constelação (abreviação IAU de 3 letras, ex. "CMa"); `""` se não houver.
    pub con: &'static str,
    /// Tipo espectral original. Vazio se não houver.
    pub spect: String,
    /// Magnitude aparente V original do catálogo (vista da Terra).
    pub mag: f32,
    /// Índice de cor B−V original do catálogo (observado, com avermelhamento).
    pub ci: Option<f32>,
    /// Distância do Sol (pc) segundo o catálogo, ou estimada (ver `dist_estimated`).
    pub dist_pc: f64,
    /// A distância não vem da paralaxe: foi estimada estatisticamente ([`Catalog::place_unplaced`]).
    pub dist_estimated: bool,
}

impl StarNames {
    /// Nome mais legível disponível: próprio, Bayer/Flamsteed (ex. "9Alp CMa"), "HIP n", "HD n",
    /// "HR n", Gliese ou "HYG id".
    pub fn display_name(&self) -> String {
        if !self.proper.is_empty() {
            self.proper.clone()
        } else if !self.bf.is_empty() {
            self.bf.split_whitespace().collect::<Vec<_>>().join(" ")
        } else if let Some(h) = self.hip {
            format!("HIP {h}")
        } else if let Some(h) = self.hd {
            format!("HD {h}")
        } else if let Some(h) = self.hr {
            format!("HR {h}")
        } else if !self.gliese.is_empty() {
            self.gliese.clone()
        } else {
            format!("HYG {}", self.hyg_id)
        }
    }
}

/// Catálogo carregado: `stars` e `names` têm o mesmo comprimento e índice.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    pub stars: Vec<Star>,
    pub names: Vec<StarNames>,
    /// Estrelas sem paralaxe útil, ainda sem posição (ver [`Catalog::place_unplaced`]).
    pub unplaced: Vec<Unplaced>,
    /// [`Catalog::apply_extinction`] já foi aplicada.
    pub dereddened: bool,
}

/// Estrela do catálogo de que só se conhecem a direção e a fotometria (o HYG não dá distância
/// quando a paralaxe é ausente, negativa ou menor que ~1 mas — a maior distância válida é
/// 990 pc). São ~10 mil, 851 delas com V ≤ 7.5: quase todas supergigantes e gigantes distantes.
#[derive(Clone, Debug, PartialEq)]
pub struct Unplaced {
    /// Direção equatorial (unitária) Sol → estrela.
    pub dir_eq: DVec3,
    /// Nomes e fotometria (`mag`, `ci`, `spect`); `dist_pc` = 0 até ser colocada.
    pub names: StarNames,
}

impl Unplaced {
    /// Direção em coordenadas de mundo (unitária) Sol → estrela.
    pub fn dir_world(&self) -> DVec3 {
        (sv_core::frame::EQ_TO_GAL * self.dir_eq).normalize()
    }

    /// Teff e classe de luminosidade do tipo espectral, se houver.
    pub fn spect_hints(&self) -> (Option<f64>, Option<sv_core::StarKind>) {
        let sp = spect::parse_spect(&self.names.spect);
        (sp.teff, sp.kind)
    }
}

impl Catalog {
    pub fn len(&self) -> usize {
        self.stars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stars.is_empty()
    }

    /// Estrela e nomes pelo índice.
    pub fn get(&self, i: usize) -> Option<(&Star, &StarNames)> {
        Some((self.stars.get(i)?, self.names.get(i)?))
    }

    /// Desavermelha as estrelas com paralaxe: `av(pos)` é a extinção A_V do Sol até a posição
    /// de mundo `pos`; M_V −= A_V e B−V −= A_V/[`R_V`], e Teff, raio e tipo são refeitos. As
    /// magnitudes do HYG são as observadas — com a poeira —, e o render aplica a extinção de novo:
    /// sem isto as estrelas do catálogo sairiam apagadas duas vezes. Idempotente (só a primeira
    /// chamada tem efeito). O Sol e as estrelas colocadas por [`Catalog::place_unplaced`] (que
    /// já saem desavermelhadas) ficam como estão.
    pub fn apply_extinction(&mut self, av: impl Fn(DVec3) -> f64 + Sync) {
        if self.dereddened {
            return;
        }
        self.dereddened = true;
        self.stars.par_iter_mut().zip(self.names.par_iter()).skip(1).for_each(|(s, n)| {
            if n.dist_estimated {
                return;
            }
            let a = av(s.pos);
            if !(a > 0.0) {
                return;
            }
            let absmag_obs = s.abs_mag();
            if let Some((lum_v, teff, radius, kind)) = hyg::physical(absmag_obs - a, &n.spect, n.ci.map(|c| c as f64 - a / R_V)) {
                (s.lum_v, s.teff, s.radius_rsun, s.kind) = (lum_v, teff, radius, kind);
            }
        });
    }

    /// Coloca as estrelas sem paralaxe: `f` devolve a distância (pc) e a extinção A_V até ela
    /// (por exemplo sorteadas de uma posterior). A estrela entra desavermelhada, com
    /// `names.dist_estimated`, no fim de `stars`/`names`. Devolve quantas foram colocadas; as
    /// recusadas por `f` são descartadas.
    pub fn place_unplaced(&mut self, f: impl Fn(&Unplaced) -> Option<(f64, f64)> + Sync) -> usize {
        let unplaced = std::mem::take(&mut self.unplaced);
        let placed: Vec<(Star, StarNames)> = unplaced
            .par_iter()
            .filter_map(|u| {
                let (d, a) = f(u)?;
                if !(d > 0.0 && d.is_finite()) {
                    return None;
                }
                let n = &u.names;
                let absmag = n.mag as f64 - 5.0 * (d / 10.0).log10() - a;
                let (lum_v, teff, radius, kind) = hyg::physical(absmag, &n.spect, n.ci.map(|c| c as f64 - a / R_V))?;
                let pos = SUN_POS + u.dir_world() * d;
                Some((Star { pos, lum_v, teff, radius_rsun: radius, kind, catalog_index: 0 }, StarNames { dist_pc: d, dist_estimated: true, ..n.clone() }))
            })
            .collect();
        let count = placed.len();
        for (mut s, n) in placed {
            s.catalog_index = self.stars.len() as u32;
            self.stars.push(s);
            self.names.push(n);
        }
        count
    }

    /// Distância (pc) da estrela `i` ao Sol, pela posição de mundo.
    pub fn distance_from_sun(&self, i: usize) -> f64 {
        (self.stars[i].pos - SUN_POS).length()
    }

    /// Magnitude aparente V da estrela `i` vista do Sol, pelo `lum_v` e pela posição de mundo
    /// (sem extinção). Para o próprio Sol devolve −∞.
    pub fn apparent_mag_from_sun(&self, i: usize) -> f64 {
        sv_core::photometry::apparent_mag(self.stars[i].abs_mag(), self.distance_from_sun(i))
    }

    /// Procura por nome próprio, "HIP n", "HD n", "HR n", designação Gliese ou Bayer/Flamsteed
    /// do HYG (ex. "9Alp CMa" ou "Alp CMa"); sem diferenciar maiúsculas. Retorna o índice.
    /// Busca linear (~100 µs–1 ms): para uso interativo, não por quadro.
    pub fn find(&self, query: &str) -> Option<usize> {
        let q = query.trim();
        let norm = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase();
        let qn = norm(q);
        if qn.is_empty() {
            return None;
        }
        let num = |prefix: &str| -> Option<u32> { qn.strip_prefix(prefix).and_then(|r| r.trim().parse().ok()) };
        if let Some(h) = num("hip") {
            return self.names.iter().position(|n| n.hip == Some(h));
        }
        if let Some(h) = num("hd") {
            return self.names.iter().position(|n| n.hd == Some(h));
        }
        if let Some(h) = num("hr") {
            return self.names.iter().position(|n| n.hr == Some(h));
        }
        if let Some(i) = self.names.iter().position(|n| n.proper.eq_ignore_ascii_case(q)) {
            return Some(i);
        }
        if let Some(i) = self.names.iter().position(|n| !n.gliese.is_empty() && norm(&n.gliese) == qn) {
            return Some(i);
        }
        self.names.iter().position(|n| {
            if n.bf.is_empty() {
                return false;
            }
            let b = norm(&n.bf);
            // aceita sem o número Flamsteed na frente ("Alp CMa")
            b == qn || b.trim_start_matches(|c: char| c.is_ascii_digit()) == qn
        })
    }
}

/// Magnitude aparente V até a qual o catálogo é considerado completo (vista do Sol).
///
/// O HYG é dominado pelo Hipparcos, cujo "Survey" (~52 000 estrelas) é completo até
/// V = 7.9 + 1.1·|sin b| para tipos espectrais até G5 e V = 7.3 + 1.1·|sin b| para tipos mais
/// frios (ESA 1997, *The Hipparcos and Tycho Catalogues*, vol. 1, §1.1). O pior caso —
/// estrelas frias no plano galáctico — é 7.3; fora do plano e para os tipos quentes (a maioria
/// das estrelas brilhantes) o limite passa de 7.9. O valor 7.5 é o meio-termo adotado, e as
/// contagens acumuladas do catálogo convertido (exemplo `catalog_report`) confirmam: 4939 estrelas
/// até V = 6, 15100 até 7, 24836 até 7.5, 39694 até 8 e 78004 até 9. As contagens clássicas do
/// céu inteiro são de cerca de 5 mil, 15 mil, 42 mil (V = 8) e 120 mil (V = 9): o catálogo está
/// essencialmente completo até 7, tem ~95% em 8 e só ~65% em 9. O crescimento por meia
/// magnitude, ×1.75 enquanto está completo, cai para ×1.64 em 7.5, ×1.47 em 8.5 e ×1.33 em 9.
/// Além de 7.5 o gerador procedural passa a responder pelas estrelas.
///
/// Ressalva: 3.3% das linhas do HYG com V ≤ 7.5 (851 de 25791; 105 até V = 6) não têm paralaxe
/// utilizável e ficam de fora (ver [`INVALID_DIST_PC`]) — quase todas supergigantes distantes.
pub fn completeness_mag() -> f64 {
    7.5
}

/// Limite de completeza do Hipparcos Survey em função da latitude galáctica `b` (rad),
/// para estrelas frias (o caso mais restritivo): `7.3 + 1.1·|sin b|`.
pub fn completeness_mag_at_latitude(b_rad: f64) -> f64 {
    7.3 + 1.1 * b_rad.sin().abs()
}

/// Caminho padrão do cache binário para um CSV em `data/hyg/` → `data/cache/hyg.bin`.
pub fn default_cache_path(csv: &Path) -> PathBuf {
    let dir = csv.parent().unwrap_or(Path::new(""));
    let data = dir.parent().unwrap_or(dir);
    data.join("cache").join("hyg.bin")
}

/// Procura o arquivo do HYG: variável de ambiente `SV_HYG`, depois `data/hyg/<nome>` no diretório
/// atual e nos ancestrais, e por fim relativo ao workspace deste crate (útil em `cargo test`).
pub fn find_hyg_file() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("SV_HYG").map(PathBuf::from) {
        if p.is_file() {
            return Some(p);
        }
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.extend(cwd.ancestors().map(Path::to_path_buf));
    }
    roots.extend(Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().map(Path::to_path_buf));
    for r in roots {
        for name in HYG_FILE_NAMES {
            let p = r.join("data").join("hyg").join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Carrega o HYG de `path` (`.csv` ou `.csv.gz`) usando o cache em [`default_cache_path`].
///
/// Com cache válido a carga é uma leitura de arquivo + decodificação (poucos ms); sem cache o
/// CSV é descomprimido e convertido (centenas de ms) e o cache é gravado. Falha de leitura ou
/// gravação do cache nunca é erro: só gera aviso no log.
pub fn load_hyg(path: &Path) -> anyhow::Result<Catalog> {
    load_hyg_with_cache(path, Some(&default_cache_path(path)))
}

/// Como [`load_hyg`], com caminho de cache explícito (`None` = sem cache).
pub fn load_hyg_with_cache(path: &Path, cache_path: Option<&Path>) -> anyhow::Result<Catalog> {
    let t0 = std::time::Instant::now();
    let meta = std::fs::metadata(path).map_err(|e| anyhow::anyhow!("HYG {}: {e}", path.display()))?;
    let stamp = cache::SourceStamp::from_metadata(&meta);
    if let Some(cp) = cache_path {
        match cache::read(cp, &stamp) {
            Ok(Some(cat)) => {
                log::info!("HYG: {} estrelas do cache {} em {:.1?}", cat.len(), cp.display(), t0.elapsed());
                return Ok(cat);
            }
            Ok(None) => log::info!("HYG: cache {} ausente ou desatualizado", cp.display()),
            Err(e) => log::warn!("HYG: cache {} inválido: {e:#}", cp.display()),
        }
    }
    let cat = hyg::parse_file(path)?;
    log::info!("HYG: {} estrelas lidas de {} em {:.0?}", cat.len(), path.display(), t0.elapsed());
    if let Some(cp) = cache_path {
        if let Err(e) = cache::write(cp, &stamp, &cat) {
            log::warn!("HYG: não foi possível gravar o cache {}: {e:#}", cp.display());
        }
    }
    Ok(cat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constellations() {
        assert_eq!(intern_constellation("CMa"), "CMa");
        assert_eq!(intern_constellation(" cma "), "CMa");
        assert_eq!(intern_constellation(""), "");
        assert_eq!(intern_constellation("Xyz"), "");
        for (i, c) in CONSTELLATIONS.iter().enumerate() {
            assert_eq!(constellation_code(c) as usize, i + 1, "{c} duplicada?");
            assert_eq!(constellation_from_code(i as u8 + 1), *c);
        }
        assert_eq!(constellation_from_code(200), "");
    }

    #[test]
    fn display_names() {
        let mut n = StarNames { hyg_id: 42, ..StarNames::default() };
        assert_eq!(n.display_name(), "HYG 42");
        n.gliese = "Gl 1".into();
        assert_eq!(n.display_name(), "Gl 1");
        n.hr = Some(3);
        assert_eq!(n.display_name(), "HR 3");
        n.hd = Some(2);
        assert_eq!(n.display_name(), "HD 2");
        n.hip = Some(1);
        assert_eq!(n.display_name(), "HIP 1");
        n.bf = "9Alp CMa".into();
        assert_eq!(n.display_name(), "9Alp CMa");
        n.proper = "Sirius".into();
        assert_eq!(n.display_name(), "Sirius");
    }

    #[test]
    fn cache_path() {
        assert_eq!(default_cache_path(Path::new("data/hyg/hygdata_v41.csv.gz")), Path::new("data/cache/hyg.bin"));
        assert_eq!(default_cache_path(Path::new("x.csv")), Path::new("cache/hyg.bin"));
        assert_eq!(completeness_mag(), 7.5);
    }
}
