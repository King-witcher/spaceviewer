//! Formatação de distâncias e velocidades para o HUD.

use sv_core::frame::{AU_PC, KM_PC, LY_PC};

/// Velocidade da luz em pc/s (299 792.458 km/s).
pub const C_PC_PER_S: f64 = 299_792.458 * KM_PC;

/// Número com ~4 algarismos significativos, sem notação científica até 1e7.
fn sig4(x: f64) -> String {
    let a = x.abs();
    if a == 0.0 {
        "0".to_owned()
    } else if !(1.0e-3..1.0e7).contains(&a) {
        format!("{x:.2e}")
    } else if a >= 1000.0 {
        format!("{x:.0}")
    } else if a >= 100.0 {
        format!("{x:.1}")
    } else if a >= 10.0 {
        format!("{x:.2}")
    } else {
        format!("{x:.3}")
    }
}

/// Escolhe a unidade de comprimento para `pc` (≥ 0): devolve (valor na unidade, unidade).
///
/// | faixa                     | unidade |
/// |---------------------------|---------|
/// | < 1 km                    | m       |
/// | 1 km .. 0.01 AU           | km      |
/// | 0.01 AU .. 0.1 ly         | AU      |
/// | 0.1 ly .. 1 pc            | ly      |
/// | 1 pc .. 1 kpc             | pc      |
/// | 1 kpc .. 1 Mpc            | kpc     |
/// | ≥ 1 Mpc                   | Mpc     |
fn length_unit(pc: f64) -> (f64, &'static str) {
    if pc < KM_PC {
        (pc / (KM_PC * 1.0e-3), "m")
    } else if pc < 0.01 * AU_PC {
        (pc / KM_PC, "km")
    } else if pc < 0.1 * LY_PC {
        (pc / AU_PC, "AU")
    } else if pc < 1.0 {
        (pc / LY_PC, "ly")
    } else if pc < 1.0e3 {
        (pc, "pc")
    } else if pc < 1.0e6 {
        (pc * 1.0e-3, "kpc")
    } else {
        (pc * 1.0e-6, "Mpc")
    }
}

/// Distância legível a partir de parsecs: "384400 km", "1.000 AU", "4.246 ly", "2.637 pc",
/// "8.178 kpc"… (unidade conforme a faixa: m, km, AU, ly, pc, kpc, Mpc; ~4 algarismos).
/// Valores negativos mantêm o sinal; não finitos viram "∞" ou "?".
pub fn format_distance(pc: f64) -> String {
    if pc.is_nan() {
        return "?".to_owned();
    }
    let sign = if pc < 0.0 { "-" } else { "" };
    if pc.is_infinite() {
        return format!("{sign}∞");
    }
    let (value, unit) = length_unit(pc.abs());
    format!("{sign}{} {unit}", sig4(value))
}

/// Distância com a unidade de [`format_distance`] e, quando ela for pc/kpc/Mpc, também em anos-luz
/// ("2.637 pc · 8.601 ly", "8.178 kpc · 26673 ly"). Abaixo de 1 pc é igual a [`format_distance`].
pub fn format_distance_ly(pc: f64) -> String {
    let main = format_distance(pc);
    if pc.is_finite() && pc.abs() >= 1.0 {
        let ly = pc.abs() / LY_PC;
        let ly_s = if ly >= 1.0e7 { format!("{ly:.2e}") } else { sig4(ly) };
        format!("{main} · {ly_s} ly")
    } else {
        main
    }
}

/// Velocidade legível a partir de pc/s. Abaixo de 1% de c: "12.50 m/s", "29.78 km/s". Acima:
/// unidade de distância por segundo seguida do múltiplo de c — "150000 km/s (0.500 c)",
/// "1.000 AU/s (499.0 c)", "1.000 pc/s (1.03e8 c)". Usa o módulo (velocidade escalar).
pub fn format_speed(pc_per_s: f64) -> String {
    if pc_per_s.is_nan() {
        return "?".to_owned();
    }
    let v = pc_per_s.abs();
    if v.is_infinite() {
        return "∞".to_owned();
    }
    let (value, unit) = length_unit(v);
    let c = v / C_PC_PER_S;
    if c < 0.01 {
        format!("{} {unit}/s", sig4(value))
    } else {
        format!("{} {unit}/s ({} c)", sig4(value), sig4(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances() {
        assert_eq!(format_distance(0.0), "0 m");
        assert_eq!(format_distance(1.0 * KM_PC * 1e-3), "1.000 m");
        assert_eq!(format_distance(250.0 * KM_PC * 1e-3), "250.0 m");
        assert_eq!(format_distance(384_400.0 * KM_PC), "384400 km");
        assert_eq!(format_distance(695_700.0 * KM_PC), "695700 km");
        assert_eq!(format_distance(AU_PC), "1.000 AU");
        assert_eq!(format_distance(30.07 * AU_PC), "30.07 AU");
        assert_eq!(format_distance(4.246 * LY_PC), "1.302 pc");
        assert_eq!(format_distance(0.5 * LY_PC), "0.500 ly");
        assert_eq!(format_distance(2.6371), "2.637 pc");
        assert_eq!(format_distance(152.67), "152.7 pc");
        assert_eq!(format_distance(8178.0), "8.178 kpc");
        assert_eq!(format_distance(778_000.0), "778.0 kpc");
        assert_eq!(format_distance(2.5e6), "2.500 Mpc");
        assert_eq!(format_distance(-2.0), "-2.000 pc");
        assert_eq!(format_distance(f64::NAN), "?");
        assert_eq!(format_distance(f64::INFINITY), "∞");
        assert_eq!(format_distance(f64::NEG_INFINITY), "-∞");
        // nunca vazio nem "NaN" em toda a faixa
        let mut d = 1e-30;
        while d < 1e15 {
            let s = format_distance(d);
            assert!(!s.contains("NaN") && s.contains(' '), "{d}: {s}");
            d *= 3.7;
        }
    }

    #[test]
    fn unit_boundaries_are_continuous() {
        // logo abaixo e logo acima de cada troca de unidade os valores são coerentes
        assert_eq!(format_distance(0.9999 * KM_PC), "999.9 m");
        assert_eq!(format_distance(1.0001 * KM_PC), "1.000 km");
        assert!(format_distance(0.00999 * AU_PC).ends_with(" km"));
        assert_eq!(format_distance(0.0101 * AU_PC), "0.010 AU");
        assert!(format_distance(0.0999 * LY_PC).ends_with(" AU"));
        assert_eq!(format_distance(0.1001 * LY_PC), "0.100 ly");
        assert_eq!(format_distance(0.9999), "3.261 ly");
        assert_eq!(format_distance(999.9), "999.9 pc");
        assert_eq!(format_distance(1000.0), "1.000 kpc");
        assert_eq!(format_distance(1.0e6), "1.000 Mpc");
    }

    #[test]
    fn distances_with_ly() {
        assert_eq!(format_distance_ly(2.6371), "2.637 pc · 8.601 ly");
        assert_eq!(format_distance_ly(8178.0), "8.178 kpc · 26673 ly");
        assert_eq!(format_distance_ly(AU_PC), "1.000 AU");
        assert_eq!(format_distance_ly(0.5 * LY_PC), "0.500 ly");
        assert_eq!(format_distance_ly(f64::NAN), "?");
    }

    #[test]
    fn speeds() {
        assert_eq!(format_speed(0.0), "0 m/s");
        assert_eq!(format_speed(1.0e-3 * KM_PC), "1.000 m/s");
        assert_eq!(format_speed(29.78 * KM_PC), "29.78 km/s");
        assert_eq!(format_speed(0.5 * C_PC_PER_S), "149896 km/s (0.500 c)");
        assert_eq!(format_speed(C_PC_PER_S), "299792 km/s (1.000 c)");
        assert_eq!(format_speed(AU_PC), "1.000 AU/s (499.0 c)");
        assert_eq!(format_speed(LY_PC), "1.000 ly/s (3.16e7 c)");
        assert_eq!(format_speed(1.0), "1.000 pc/s (1.03e8 c)");
        assert_eq!(format_speed(2500.0), "2.500 kpc/s (2.57e11 c)");
        assert_eq!(format_speed(1.0e6), "1.000 Mpc/s (1.03e14 c)");
        assert_eq!(format_speed(-1.0), "1.000 pc/s (1.03e8 c)");
        assert_eq!(format_speed(f64::NAN), "?");
        assert_eq!(format_speed(f64::INFINITY), "∞");
        // 1 ano-luz por ano = c
        assert!((LY_PC / (365.25 * 86400.0) / C_PC_PER_S - 1.0).abs() < 1e-5);
    }
}
