//! Ficha da estrela selecionada: título (nome) e linhas de informação.

use glam::DVec3;
use sv_core::frame::{KM_PC, SUN_POS};
use sv_core::{color, photometry, stellar, Star, StarKind};
use sv_galaxy::Galaxy;
use sv_nav::{format_distance_ly, WhiteBalance};

/// Ficha pronta para desenhar.
#[derive(Clone, Debug)]
pub struct StarInfo {
    pub title: String,
    /// (rótulo, valor); rótulo vazio = continuação da linha anterior.
    pub rows: Vec<(String, String)>,
    /// Cor da estrela (sRGB 8 bits, normalizada pelo canal maior), para a amostra.
    pub swatch: [u8; 3],
    /// Linha da temperatura (onde a amostra é desenhada).
    pub swatch_row: usize,
}

/// Chave de cache: a mesma estrela vista do mesmo lugar dá a mesma ficha.
pub fn star_key(s: &Star) -> (u64, u64, u64, u32) {
    (s.pos.x.to_bits(), s.pos.y.to_bits(), s.pos.z.to_bits(), s.lum_v.to_bits())
}

pub fn kind_name(k: StarKind) -> &'static str {
    match k {
        StarKind::MainSequence => "sequência principal",
        StarKind::Subgiant => "subgigante",
        StarKind::Giant => "gigante",
        StarKind::Supergiant => "supergigante",
        StarKind::WhiteDwarf => "anã branca",
        StarKind::BrownDwarf => "anã marrom",
    }
}

pub fn spectral_letter(teff: f32) -> char {
    match teff {
        t if t >= 30000.0 => 'O',
        t if t >= 10000.0 => 'B',
        t if t >= 7500.0 => 'A',
        t if t >= 6000.0 => 'F',
        t if t >= 5200.0 => 'G',
        t if t >= 3700.0 => 'K',
        t if t >= 2400.0 => 'M',
        t if t >= 1300.0 => 'L',
        _ => 'T',
    }
}

const GREEK: [(&str, &str); 24] = [
    ("Alp", "α"),
    ("Bet", "β"),
    ("Gam", "γ"),
    ("Del", "δ"),
    ("Eps", "ε"),
    ("Zet", "ζ"),
    ("Eta", "η"),
    ("The", "θ"),
    ("Iot", "ι"),
    ("Kap", "κ"),
    ("Lam", "λ"),
    ("Mu", "μ"),
    ("Nu", "ν"),
    ("Xi", "ξ"),
    ("Omi", "ο"),
    ("Pi", "π"),
    ("Rho", "ρ"),
    ("Sig", "σ"),
    ("Tau", "τ"),
    ("Ups", "υ"),
    ("Phi", "φ"),
    ("Chi", "χ"),
    ("Psi", "ψ"),
    ("Ome", "ω"),
];

fn superscript(d: char) -> char {
    match d {
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        '4' => '⁴',
        '5' => '⁵',
        '6' => '⁶',
        '7' => '⁷',
        '8' => '⁸',
        '9' => '⁹',
        '0' => '⁰',
        c => c,
    }
}

/// Separa a designação Bayer/Flamsteed do HYG ("9Alp CMa", "Alp1Cen", "61    Cyg") em
/// (Bayer com letra grega, ex. "α CMa"; Flamsteed, ex. "9 CMa").
pub fn split_bayer_flamsteed(bf: &str) -> (Option<String>, Option<String>) {
    let bf = bf.trim();
    if bf.len() < 4 || !bf.is_char_boundary(bf.len() - 3) {
        return (None, None);
    }
    let (head, con) = bf.split_at(bf.len() - 3);
    let head = head.trim();
    let digits: String = head.chars().take_while(|c| c.is_ascii_digit()).collect();
    let rest = head[digits.len()..].trim();
    let flam = (!digits.is_empty()).then(|| format!("{digits} {con}"));
    let bayer = (!rest.is_empty()).then(|| {
        let letters: String = rest.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
        let index: String = rest[letters.len()..].chars().map(superscript).collect();
        let greek = GREEK.iter().find(|(a, _)| a.eq_ignore_ascii_case(&letters)).map_or(letters.as_str(), |(_, g)| g);
        format!("{greek}{index} {con}")
    });
    (bayer, flam)
}

/// Nome curto para marcadores e mensagens.
pub fn short_name(catalog: &sv_catalog::Catalog, s: &Star) -> String {
    if s.catalog_index != Star::PROCEDURAL {
        if let Some(n) = catalog.names.get(s.catalog_index as usize) {
            if !n.proper.is_empty() {
                return n.proper.clone();
            }
            let (bayer, flam) = split_bayer_flamsteed(&n.bf);
            if let Some(b) = bayer.or(flam) {
                return b;
            }
            return n.display_name();
        }
    }
    format!("Estrela procedural #{}", procedural_id(s))
}

/// Identificador estável de uma estrela procedural (a galáxia é determinística): hash da posição.
pub fn procedural_id(s: &Star) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in [s.pos.x.to_bits(), s.pos.y.to_bits(), s.pos.z.to_bits(), s.lum_v.to_bits() as u64] {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 29;
    }
    format!("{:06X}", h & 0xFF_FFFF)
}

const POP_LABELS: [&str; sv_galaxy::N_POP] =
    ["disco fino jovem", "disco fino intermediário", "disco fino velho", "disco espesso", "bojo/barra", "halo"];

fn fmt_lum(l: f64) -> String {
    if !(l > 0.0) {
        "0".into()
    } else if l >= 1e5 || l < 1e-3 {
        format!("{l:.2e}")
    } else if l >= 100.0 {
        format!("{l:.0}")
    } else if l >= 1.0 {
        format!("{l:.2}")
    } else {
        format!("{l:.4}")
    }
}

/// Massa estimada pela relação massa–luminosidade da sequência principal (L bolométrica em L☉).
fn ms_mass(l_bol: f64) -> f64 {
    if l_bol < 0.033 {
        (l_bol / 0.23).powf(1.0 / 2.3)
    } else if l_bol < 16.0 {
        l_bol.powf(0.25)
    } else if l_bol < 1.76e6 {
        (l_bol / 1.4).powf(1.0 / 3.5)
    } else {
        l_bol / 32000.0
    }
}

/// Cor (sRGB 8 bits) de um corpo negro de `teff` com o balanço de branco escolhido.
fn swatch_rgb(teff: f64, wb: WhiteBalance) -> [u8; 3] {
    let c = color::white_balance(color::blackbody_rgb(teff), wb.reference_k());
    let m = c[0].max(c[1]).max(c[2]).max(1e-6);
    let enc = |v: f32| {
        let v = (v / m).clamp(0.0, 1.0);
        let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u8
    };
    [enc(c[0]), enc(c[1]), enc(c[2])]
}

/// Monta a ficha. `dust`: calcula também a magnitude com extinção (integral ao longo da linha de
/// visada; alguns ms — chame só quando a estrela ou a câmera mudarem).
pub fn build(catalog: &sv_catalog::Catalog, galaxy: &Galaxy, s: &Star, cam: DVec3, dust: bool, wb: WhiteBalance) -> StarInfo {
    let names = (s.catalog_index != Star::PROCEDURAL).then(|| catalog.names.get(s.catalog_index as usize)).flatten();
    let mut rows: Vec<(String, String)> = Vec::new();
    macro_rules! row {
        ($a:expr, $b:expr) => {
            rows.push(($a.to_string(), $b))
        };
    }

    // Designações.
    let title = short_name(catalog, s);
    if let Some(n) = names {
        let (bayer, flam) = split_bayer_flamsteed(&n.bf);
        let mut ids: Vec<String> = Vec::new();
        for d in [bayer, flam].into_iter().flatten() {
            if d != title {
                ids.push(d);
            }
        }
        if !n.gliese.is_empty() && n.gliese != title {
            ids.push(n.gliese.clone());
        }
        if let Some(h) = n.hip {
            ids.push(format!("HIP {h}"));
        }
        if let Some(h) = n.hd {
            ids.push(format!("HD {h}"));
        }
        if let Some(h) = n.hr {
            ids.push(format!("HR {h}"));
        }
        if ids.is_empty() {
            ids.push(format!("HYG {}", n.hyg_id));
        }
        // até três por linha
        for (i, chunk) in ids.chunks(3).enumerate() {
            row!(if i == 0 { "Designações" } else { "" }, chunk.join(" · "));
        }
        if !n.con.is_empty() {
            row!(
                "Constelação",
                match sv_catalog::constellation_name_pt(n.con) {
                    Some(pt) => format!("{pt} ({})", n.con),
                    None => n.con.to_owned(),
                }
            );
        }
        row!("Origem", "catálogo HYG".into());
        if n.dist_estimated {
            row!("", "sem paralaxe: distância estimada".into());
        }
    } else {
        row!("Origem", "galáxia procedural".into());
    }

    // Tipo e física.
    let spect = names.map(|n| n.spect.trim()).filter(|t| !t.is_empty() && *t != "~");
    let kind = kind_name(s.kind);
    match spect {
        Some(t) => row!("Tipo espectral", format!("{t} ({kind})")),
        None => row!("Tipo espectral", format!("{} ({kind})", spectral_letter(s.teff))),
    }
    let swatch_row = rows.len();
    row!("Temperatura", format!("{:.0} K", s.teff));
    let m_abs = s.abs_mag();
    let l_bol = 10f64.powf(-0.4 * (m_abs + stellar::bolometric_correction_v(s.teff as f64) - stellar::M_BOL_SUN));
    row!("Luminosidade", format!("{} L☉ (bolométrica)", fmt_lum(l_bol)));
    row!("", format!("{} L☉ no visível (V)", fmt_lum(s.lum_v as f64)));
    let r_km = s.radius_rsun as f64 * sv_core::frame::RSUN_PC / KM_PC;
    if s.radius_rsun < 0.05 {
        row!("Raio", format!("{:.4} R☉ ({:.0} km)", s.radius_rsun, r_km));
    } else {
        row!("Raio", format!("{:.3} R☉", s.radius_rsun));
    }
    if s.kind == StarKind::MainSequence && l_bol.is_finite() && l_bol > 0.0 {
        row!("Massa", format!("≈ {:.2} M☉ (estimada)", ms_mass(l_bol)));
    }

    // Magnitudes.
    row!("Mag. absoluta", format!("{m_abs:+.2}"));
    let d = (s.pos - cam).length();
    let m_here = photometry::apparent_mag(m_abs, d.max(1e-12));
    if dust {
        let av = sv_galaxy::extinction_av(cam, s.pos);
        if av >= 0.01 {
            row!("Mag. aparente", format!("{:+.2} daqui", m_here + av));
            row!("", format!("{m_here:+.2} sem poeira (extinção A_V {av:.2})"));
        } else {
            row!("Mag. aparente", format!("{m_here:+.2} daqui"));
        }
    } else {
        row!("Mag. aparente", format!("{m_here:+.2} daqui"));
    }
    if let Some(n) = names {
        if s.catalog_index != 0 {
            row!("", format!("{:+.2} da Terra (catálogo)", n.mag));
        }
    }

    // Distâncias.
    row!("Distância", format_distance_ly(d));
    let d_sun = (s.pos - SUN_POS).length();
    if s.catalog_index != 0 {
        let est = names.is_some_and(|n| n.dist_estimated);
        row!("Do Sol", format!("{}{}", if est { "≈ " } else { "" }, format_distance_ly(d_sun)));
    }
    if d < 1.0 {
        // perto: em raios da estrela também ajuda a ter noção
        row!("", format!("{:.1} raios da estrela", d / s.radius_pc().max(1e-30)));
    }

    // População (procedurais): probabilidade de cada componente onde a estrela está.
    if names.is_none() {
        let dens = galaxy.density(s.pos);
        let band = sv_core::octree::band_level(m_abs) as usize;
        let w: Vec<f64> = (0..sv_galaxy::N_POP).map(|p| dens[p] * galaxy.population(p).frac.get(band).copied().unwrap_or(0.0)).collect();
        let sum: f64 = w.iter().sum();
        if sum > 0.0 {
            let mut idx: Vec<usize> = (0..w.len()).collect();
            idx.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
            let best = idx[0];
            let p = 100.0 * w[best] / sum;
            let mut txt = format!("{} ({p:.0}%)", POP_LABELS[best]);
            if p < 90.0 && w[idx[1]] / sum > 0.05 {
                txt.push_str(&format!(", {} ({:.0}%)", POP_LABELS[idx[1]], 100.0 * w[idx[1]] / sum));
            }
            row!("População", txt);
        }
    }

    StarInfo { title, rows, swatch: swatch_rgb(s.teff as f64, wb), swatch_row }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bayer_flamsteed() {
        assert_eq!(split_bayer_flamsteed("9Alp CMa"), (Some("α CMa".into()), Some("9 CMa".into())));
        assert_eq!(split_bayer_flamsteed("Alp1Cen"), (Some("α¹ Cen".into()), None));
        assert_eq!(split_bayer_flamsteed("61    Cyg"), (None, Some("61 Cyg".into())));
        assert_eq!(split_bayer_flamsteed("58Alp Ori").0.as_deref(), Some("α Ori"));
        assert_eq!(split_bayer_flamsteed(""), (None, None));
    }
}

#[cfg(test)]
mod build_tests {
    use super::*;

    #[test]
    fn procedural_star_card() {
        let galaxy = Galaxy::new(Vec::new(), f64::NEG_INFINITY);
        let catalog = sv_catalog::Catalog::default();
        let s = Star {
            pos: DVec3::new(-4000.0, 300.0, 10.0),
            lum_v: 0.3,
            teff: 4800.0,
            radius_rsun: 0.8,
            kind: StarKind::MainSequence,
            catalog_index: Star::PROCEDURAL,
        };
        let info = build(&catalog, &galaxy, &s, DVec3::new(-4000.0, 300.0, 11.0), true, WhiteBalance::SunWhite);
        assert!(info.title.starts_with("Estrela procedural #"), "{}", info.title);
        let text: Vec<String> = info.rows.iter().map(|(a, b)| format!("{a}: {b}")).collect();
        println!("{}\n{}", info.title, text.join("\n"));
        assert!(text.iter().any(|l| l.starts_with("População: ")), "{text:?}");
        assert!(text.iter().any(|l| l.starts_with("Massa: ")));
        assert_eq!(info.rows[info.swatch_row].0, "Temperatura");
    }
}
