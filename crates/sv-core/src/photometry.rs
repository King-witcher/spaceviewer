//! Fotometria: magnitudes, luminosidade V, irradiância e exposição.
//!
//! "Energia" de uma estrela na tela = irradiância * `exposure_scale(m_white)`, em
//! unidades de "um pixel totalmente branco" (valor linear 1.0 num pixel).
//! Uma estrela de magnitude aparente `m_white` deposita exatamente energia 1.0.

pub const M_SUN_V: f64 = 4.83;
const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;

pub fn lum_v_from_abs_mag(m_abs: f64) -> f64 {
    10f64.powf(-0.4 * (m_abs - M_SUN_V))
}

pub fn abs_mag_from_lum_v(lum_v: f64) -> f64 {
    M_SUN_V - 2.5 * lum_v.log10()
}

/// Irradiância (L☉V/pc²) de uma fonte de luminosidade `lum_v` a `d_pc`.
pub fn irradiance(lum_v: f64, d_pc: f64) -> f64 {
    lum_v / (FOUR_PI * d_pc * d_pc)
}

pub fn apparent_mag_from_irradiance(e: f64) -> f64 {
    M_SUN_V - 2.5 * (e * FOUR_PI * 100.0).log10()
}

pub fn irradiance_from_apparent_mag(m: f64) -> f64 {
    10f64.powf(-0.4 * (m - M_SUN_V)) / (FOUR_PI * 100.0)
}

pub fn apparent_mag(m_abs: f64, d_pc: f64) -> f64 {
    m_abs + 5.0 * (d_pc / 10.0).log10()
}

/// Distância (pc) em que uma estrela de magnitude absoluta `m_abs` fica com magnitude aparente `m`.
pub fn distance_for_apparent_mag(m_abs: f64, m: f64) -> f64 {
    10f64.powf((m - m_abs + 5.0) / 5.0)
}

/// Fator que converte irradiância em energia de tela (1.0 = um pixel branco).
pub fn exposure_scale(m_white: f64) -> f64 {
    1.0 / irradiance_from_apparent_mag(m_white)
}

/// Magnitude limite: estrelas mais fracas que isto depositam menos que `e_min` de energia.
pub fn limiting_mag(m_white: f64, e_min: f64) -> f64 {
    m_white - 2.5 * e_min.log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrips() {
        let e = irradiance(1.0, 10.0);
        assert!((apparent_mag_from_irradiance(e) - M_SUN_V).abs() < 1e-9);
        assert!((exposure_scale(3.0) * irradiance_from_apparent_mag(3.0) - 1.0).abs() < 1e-12);
        assert!((distance_for_apparent_mag(4.83, 4.83) - 10.0).abs() < 1e-9);
        assert!((limiting_mag(0.0, 0.01) - 5.0).abs() < 1e-9);
    }
}
