//! Interpretação (aproximada) de tipos espectrais MK: Teff, classe de luminosidade, anã branca;
//! e classificação pela posição no diagrama HR quando o tipo espectral não informa.

use sv_core::stellar::{lum_bol_from_mv, radius_from_lum_teff};
use sv_core::StarKind;

/// Maior raio (R☉) aceito para uma anã branca (as de menor massa conhecida têm ~0.03 R☉).
pub const WD_MAX_RADIUS: f64 = 0.03;

/// Resultado da análise de uma string de tipo espectral.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpectInfo {
    /// Teff estimada pela classe/subclasse (K), se reconhecida.
    pub teff: Option<f64>,
    /// Tipo pela classe de luminosidade (ou prefixo d/g/sd/c, ou "D" de anã branca).
    pub kind: Option<StarKind>,
    pub white_dwarf: bool,
    /// Classe M (ou mais tardia) com subclasse explícita. Nessas estrelas o B−V satura
    /// (≈ 1.4–2.0 de M0 a M9, sem monotonia), então `teff` daqui é melhor que a de B−V.
    pub cool_with_subclass: bool,
}

/// Teff das anãs (classe V) por "índice contínuo" x = 10·classe + subclasse,
/// classes O=0 B=1 A=2 F=3 G=4 K=5 M=6 L=7 T=8 Y=9. Valores de Pecaut & Mamajek (2013).
const DWARF_TEFF: &[(f64, f64)] = &[
    (3.0, 44900.0),
    (5.0, 41400.0),
    (7.0, 36500.0),
    (9.0, 31900.0),
    (10.0, 31400.0),
    (11.0, 26000.0),
    (12.0, 20600.0),
    (13.0, 17000.0),
    (15.0, 15700.0),
    (18.0, 12500.0),
    (19.0, 10700.0),
    (20.0, 9700.0),
    (22.0, 8840.0),
    (25.0, 8080.0),
    (27.0, 7800.0),
    (30.0, 7220.0),
    (32.0, 6810.0),
    (35.0, 6510.0),
    (38.0, 6170.0),
    (40.0, 5920.0),
    (42.0, 5770.0),
    (45.0, 5660.0),
    (48.0, 5490.0),
    (50.0, 5280.0),
    (52.0, 5040.0),
    (55.0, 4450.0),
    (57.0, 4050.0),
    (60.0, 3850.0),
    (61.0, 3660.0),
    (62.0, 3560.0),
    (63.0, 3430.0),
    (64.0, 3210.0),
    (65.0, 3060.0),
    (66.0, 2810.0),
    (67.0, 2680.0),
    (68.0, 2570.0),
    (69.0, 2380.0),
    (70.0, 2250.0),
    (75.0, 1600.0),
    (80.0, 1300.0),
    (85.0, 1100.0),
    (90.0, 450.0),
];

/// Teff de gigantes e supergigantes (classes III a I) de F8 em diante: mais frias que as anãs
/// em G–K e mais quentes em M tardio. Escala de van Belle et al. (1999) / Dyck et al. (1996);
/// as supergigantes M de Levesque et al. (2005) ficam a ≲ 2% disto.
const GIANT_TEFF: &[(f64, f64)] = &[
    (38.0, 6170.0),
    (40.0, 5800.0),
    (45.0, 5100.0),
    (48.0, 4900.0),
    (50.0, 4770.0),
    (52.0, 4500.0),
    (54.0, 4100.0),
    (55.0, 3980.0),
    (60.0, 3880.0),
    (61.0, 3800.0),
    (62.0, 3720.0),
    (63.0, 3640.0),
    (64.0, 3560.0),
    (65.0, 3420.0),
    (66.0, 3250.0),
    (67.0, 3100.0),
    (68.0, 2890.0),
    (69.0, 2700.0),
];

/// M_V da sequência principal em função de Teff (Pecaut & Mamajek 2013), Teff decrescente.
const MS_MV: &[(f64, f64)] = &[
    (44900.0, -5.7),
    (36500.0, -4.8),
    (31400.0, -4.0),
    (20600.0, -1.7),
    (15700.0, -0.9),
    (12500.0, -0.2),
    (9700.0, 1.11),
    (8080.0, 1.84),
    (7220.0, 2.51),
    (6510.0, 3.40),
    (5920.0, 4.45),
    (5770.0, 4.79),
    (5490.0, 5.32),
    (5280.0, 5.76),
    (4450.0, 7.28),
    (4050.0, 8.15),
    (3850.0, 8.91),
    (3660.0, 9.69),
    (3560.0, 10.30),
    (3430.0, 11.14),
    (3210.0, 12.80),
    (3060.0, 14.30),
    (2810.0, 16.62),
    (2680.0, 17.81),
    (2570.0, 18.84),
    (2380.0, 19.36),
];

/// Interpolação linear em tabela monotônica em x (crescente ou decrescente), com as funções
/// `fx`/`fy` aplicadas às colunas (ex.: `ln` para interpolar em log). Satura nas pontas.
fn interp(table: &[(f64, f64)], x: f64, fx: fn(f64) -> f64, fy: fn(f64) -> f64) -> f64 {
    let last = table.len() - 1;
    let inc = table[0].0 < table[last].0;
    let before = |a: f64, b: f64| if inc { a <= b } else { a >= b };
    if before(x, table[0].0) {
        return fy(table[0].1);
    }
    for w in table.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if before(x, x1) {
            let t = (fx(x) - fx(x0)) / (fx(x1) - fx(x0));
            return fy(y0) + (fy(y1) - fy(y0)) * t;
        }
    }
    fy(table[last].1)
}

fn ident(v: f64) -> f64 {
    v
}

/// Teff (K) de uma anã de índice contínuo `x` (interpolação em log T).
fn dwarf_teff(x: f64) -> f64 {
    interp(DWARF_TEFF, x, ident, f64::ln).exp()
}

/// Teff (K) de uma gigante/supergigante de índice contínuo `x`.
fn giant_teff(x: f64) -> f64 {
    if x < GIANT_TEFF[0].0 {
        dwarf_teff(x)
    } else {
        interp(GIANT_TEFF, x, ident, f64::ln).exp()
    }
}

/// Magnitude absoluta V da sequência principal para a Teff dada.
pub fn main_sequence_mv(teff: f64) -> f64 {
    interp(MS_MV, teff.max(1.0), f64::ln, ident)
}

/// Teff (K) de uma estrela da sequência principal de magnitude absoluta `m_v` (inversa de
/// [`main_sequence_mv`]). Usada só quando não há nem B−V nem tipo espectral.
pub fn main_sequence_teff(m_v: f64) -> f64 {
    let first = MS_MV[0];
    if m_v <= first.1 {
        return first.0;
    }
    for w in MS_MV.windows(2) {
        let (t0, m0) = w[0];
        let (t1, m1) = w[1];
        if m_v <= m1 {
            let f = (m_v - m0) / (m1 - m0);
            return (t0.ln() + (t1.ln() - t0.ln()) * f).exp();
        }
    }
    MS_MV[MS_MV.len() - 1].0
}

/// Classe pela posição no diagrama HR (quando o tipo espectral não traz classe de luminosidade).
///
/// Heurística: `acima` = quantas magnitudes a estrela está acima da sequência principal de
/// mesma Teff.
/// * raio de Stefan–Boltzmann menor que [`WD_MAX_RADIUS`] e Teff > 4500 K → anã branca. (Só
///   "muito abaixo da SP" não basta: no Hipparcos há centenas de estrelas normais com paralaxe
///   superestimada que caem 4–8 mag abaixo da SP sem chegar perto da sequência das anãs brancas.)
/// * a menos de 1 mag (2 mag para estrelas quentes, cuja SP é larga) → sequência principal;
/// * estrelas frias: M_V < −2.5 → supergigante (classes I/II); M_V > 2 → subgigante se
///   Teff ≥ 4800 K (não existem subgigantes mais frias: são anãs K/M binárias, jovens ou com
///   paralaxe ruim); o resto → gigante;
/// * estrelas quentes (≥ 8000 K): M_V < −3.5 → supergigante, senão gigante.
pub fn kind_from_hr(teff: f64, m_v: f64) -> StarKind {
    let above = main_sequence_mv(teff) - m_v;
    if teff > 4500.0 && radius_from_lum_teff(lum_bol_from_mv(m_v, teff), teff) < WD_MAX_RADIUS {
        return StarKind::WhiteDwarf;
    }
    if above < 1.0 {
        return StarKind::MainSequence;
    }
    if teff >= 8000.0 {
        if above < 2.0 {
            StarKind::MainSequence
        } else if m_v < -3.5 {
            StarKind::Supergiant
        } else {
            StarKind::Giant
        }
    } else if m_v < -2.5 {
        StarKind::Supergiant
    } else if m_v > 2.0 {
        if teff >= 4800.0 {
            StarKind::Subgiant
        } else {
            StarKind::MainSequence
        }
    } else {
        StarKind::Giant
    }
}

fn class_index(c: u8) -> Option<f64> {
    Some(match c {
        b'O' => 0.0,
        b'B' => 1.0,
        b'A' => 2.0,
        b'F' => 3.0,
        b'G' => 4.0,
        b'K' => 5.0,
        b'M' => 6.0,
        b'L' => 7.0,
        b'T' => 8.0,
        b'Y' => 9.0,
        _ => return None,
    })
}

/// Lê um número decimal no início de `s` (ex.: "5.5", "2"). Retorna (valor, bytes consumidos).
fn leading_number(s: &[u8]) -> Option<(f64, usize)> {
    let mut n = 0;
    while n < s.len() && (s[n].is_ascii_digit() || (s[n] == b'.' && n > 0)) {
        n += 1;
    }
    if n == 0 {
        return None;
    }
    let txt = std::str::from_utf8(&s[..n]).ok()?.trim_end_matches('.');
    txt.parse::<f64>().ok().map(|v| (v, n))
}

/// Primeira classe de luminosidade romana (I, II, III, IV, V, VI) em `s`.
fn luminosity_class(s: &[u8]) -> Option<StarKind> {
    let mut i = 0;
    while i < s.len() {
        if s[i] == b'I' || s[i] == b'V' {
            let start = i;
            while i < s.len() && (s[i] == b'I' || s[i] == b'V') {
                i += 1;
            }
            let run = &s[start..i];
            return Some(match run {
                b"I" | b"II" => StarKind::Supergiant,
                b"III" => StarKind::Giant,
                b"IV" => StarKind::Subgiant,
                b"V" | b"VI" => StarKind::MainSequence,
                _ if run.starts_with(b"III") => StarKind::Giant,
                _ if run.starts_with(b"IV") => StarKind::Subgiant,
                _ if run.starts_with(b"V") => StarKind::MainSequence,
                _ => StarKind::Supergiant,
            });
        }
        i += 1;
    }
    None
}

/// Analisa um tipo espectral MK (ex.: "G2V", "M1-2Ia-Iab", "kA2hA5mA7V", "sdB5", "DA2", "gK0").
pub fn parse_spect(spect: &str) -> SpectInfo {
    let s = spect.trim().as_bytes();
    let mut info = SpectInfo::default();
    if s.is_empty() {
        return info;
    }
    // Anã branca: "D" maiúsculo + letras de composição + índice de temperatura (Teff = 50400/índice).
    if s[0] == b'D' {
        info.white_dwarf = true;
        info.kind = Some(StarKind::WhiteDwarf);
        let mut i = 1;
        while i < s.len() && s[i].is_ascii_uppercase() {
            i += 1;
        }
        if let Some((idx, _)) = leading_number(&s[i..]) {
            if idx > 0.3 {
                info.teff = Some((50400.0 / idx).clamp(3000.0, 150000.0));
            }
        }
        return info;
    }
    // Prefixos antigos (Mount Wilson etc.): d = anã, sd = subanã, g = gigante, sg = subgigante, c = supergigante.
    let mut i = 0;
    while i < s.len() && s[i].is_ascii_lowercase() {
        i += 1;
    }
    let prefix_kind = match &s[..i] {
        b"d" | b"sd" | b"esd" | b"usd" => Some(StarKind::MainSequence),
        b"g" => Some(StarKind::Giant),
        b"sg" => Some(StarKind::Subgiant),
        b"c" => Some(StarKind::Supergiant),
        _ => None,
    };
    if i >= s.len() {
        return info;
    }
    let c = s[i];
    let rest = &s[i + 1..];
    let Some(ci) = class_index(c) else {
        info.kind = luminosity_class(rest).or(prefix_kind);
        info.teff = match c {
            // Wolf-Rayet
            b'W' => Some(50000.0),
            // Estrelas de carbono / tipo S
            b'C' | b'R' | b'N' | b'S' => Some(3000.0),
            _ => None,
        };
        return info;
    };
    let sub = leading_number(rest);
    let (sub_value, consumed) = sub.unwrap_or((5.0, 0));
    let x = ci * 10.0 + sub_value.min(9.9);
    let lum_class = luminosity_class(&rest[consumed..]);
    info.kind = lum_class.or(prefix_kind);
    // Classes L/T/Y sem indicação de gigante: anãs marrons.
    if x >= 70.0 && !matches!(info.kind, Some(StarKind::Giant | StarKind::Supergiant)) {
        info.kind = Some(StarKind::BrownDwarf);
    }
    info.teff = Some(match info.kind {
        Some(StarKind::Giant | StarKind::Supergiant) => giant_teff(x),
        Some(StarKind::Subgiant) => (dwarf_teff(x) * giant_teff(x)).sqrt(),
        _ => dwarf_teff(x),
    });
    info.cool_with_subclass = sub.is_some() && x >= 60.0;
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_common() {
        let g2v = parse_spect("G2V");
        assert_eq!(g2v.kind, Some(StarKind::MainSequence));
        assert!((g2v.teff.unwrap() - 5770.0).abs() < 10.0);
        assert!(!g2v.cool_with_subclass);
        assert_eq!(parse_spect("M1-2Ia-Iab").kind, Some(StarKind::Supergiant));
        assert_eq!(parse_spect("K0III").kind, Some(StarKind::Giant));
        assert_eq!(parse_spect("F5IV-V").kind, Some(StarKind::Subgiant));
        assert_eq!(parse_spect("B8IVn").kind, Some(StarKind::Subgiant));
        assert_eq!(parse_spect("F7:Ib-IIv SB").kind, Some(StarKind::Supergiant));
        assert_eq!(parse_spect("kA2hA5mA7V").kind, Some(StarKind::MainSequence));
        assert_eq!(parse_spect("gK0").kind, Some(StarKind::Giant));
        assert_eq!(parse_spect("sdM4").kind, Some(StarKind::MainSequence));
        assert_eq!(parse_spect("A0m...").kind, None);
        assert_eq!(parse_spect("K-M").kind, None);
        let wd = parse_spect("DA2");
        assert!(wd.white_dwarf && (wd.teff.unwrap() - 25200.0).abs() < 1.0);
        assert_eq!(parse_spect("DG").teff, None);
        assert_eq!(parse_spect("DA:").kind, Some(StarKind::WhiteDwarf));
        assert!(parse_spect("O9.5V").teff.unwrap() > 30000.0);
        let k0iii = parse_spect("K0III").teff.unwrap();
        assert!(k0iii < 4800.0 && k0iii > 4500.0, "{k0iii}");
        assert_eq!(parse_spect(""), SpectInfo::default());
        assert_eq!(parse_spect("T6").kind, Some(StarKind::BrownDwarf));
    }

    #[test]
    fn m_types() {
        let m5 = parse_spect("M5Ve");
        assert!(m5.cool_with_subclass);
        assert!((m5.teff.unwrap() - 3060.0).abs() < 1.0);
        let m2i = parse_spect("M2Ib");
        assert_eq!(m2i.kind, Some(StarKind::Supergiant));
        assert!((m2i.teff.unwrap() - 3720.0).abs() < 1.0, "{:?}", m2i.teff);
        // gigante M tardia é mais quente que a anã de mesma subclasse
        assert!(parse_spect("M6III").teff.unwrap() > parse_spect("M6V").teff.unwrap() + 300.0);
        // sem subclasse: não confiável
        assert!(!parse_spect("M").cool_with_subclass);
        assert!(!parse_spect("K5V").cool_with_subclass);
    }

    #[test]
    fn main_sequence_tables() {
        assert!((main_sequence_mv(5770.0) - 4.79).abs() < 1e-9);
        assert!(main_sequence_mv(100000.0) <= -5.7);
        assert!(main_sequence_mv(1000.0) >= 19.0);
        for &t in &[3000.0, 4000.0, 5772.0, 8000.0, 20000.0] {
            let back = main_sequence_teff(main_sequence_mv(t));
            assert!((back / t - 1.0).abs() < 1e-9, "{t} -> {back}");
        }
    }

    #[test]
    fn hr_fallback() {
        assert_eq!(kind_from_hr(5772.0, 4.83), StarKind::MainSequence);
        assert_eq!(kind_from_hr(3200.0, 13.2), StarKind::MainSequence);
        assert_eq!(kind_from_hr(10000.0, 1.4), StarKind::MainSequence);
        assert_eq!(kind_from_hr(5500.0, 3.0), StarKind::Subgiant);
        assert_eq!(kind_from_hr(4700.0, 0.5), StarKind::Giant);
        assert_eq!(kind_from_hr(3500.0, -5.5), StarKind::Supergiant);
        assert_eq!(kind_from_hr(12000.0, -6.5), StarKind::Supergiant);
        assert_eq!(kind_from_hr(10000.0, 11.0), StarKind::WhiteDwarf);
        assert_eq!(kind_from_hr(6100.0, 14.2), StarKind::WhiteDwarf);
        // estrela B com paralaxe superestimada: abaixo da SP, mas longe de ser anã branca
        assert_eq!(kind_from_hr(16000.0, 2.9), StarKind::MainSequence);
        // anã M acima da SP (binária/jovem) não vira subgigante
        assert_eq!(kind_from_hr(3500.0, 9.0), StarKind::MainSequence);
    }
}
