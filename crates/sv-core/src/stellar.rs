//! Relações estelares empíricas.


pub const TEFF_SUN: f64 = 5772.0;
pub const M_BOL_SUN: f64 = 4.74;

/// Correção bolométrica BC_V(Teff), Flower (1996) com coeficientes corrigidos de Torres (2010).
/// M_bol = M_V + BC_V.
pub fn bolometric_correction_v(teff: f64) -> f64 {
    let lt = teff.clamp(2400.0, 50000.0).log10();
    let c: [f64; 6] = if lt < 3.70 {
        [-0.190537291496456e5, 0.155144866764412e5, -0.421278819301717e4, 0.381476328422343e3, 0.0, 0.0]
    } else if lt < 3.90 {
        [-0.370510203809015e5, 0.385672629965804e5, -0.150651486316025e5, 0.261724637119416e4, -0.170623810323864e3, 0.0]
    } else {
        [-0.118115450538963e6, 0.137145973583929e6, -0.636233812100225e5, 0.147412923562646e5, -0.170587278406872e4, 0.788731721804990e2]
    };
    let mut r = 0.0;
    for k in (0..6).rev() {
        r = r * lt + c[k];
    }
    r
}

/// Teff a partir de B−V (Ballesteros 2012).
pub fn teff_from_bv(bv: f64) -> f64 {
    let bv = bv.clamp(-0.4, 2.5);
    4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))
}

/// Luminosidade bolométrica (L☉) a partir de M_V e Teff.
pub fn lum_bol_from_mv(m_v: f64, teff: f64) -> f64 {
    10f64.powf(-0.4 * (m_v + bolometric_correction_v(teff) - M_BOL_SUN))
}

/// M_V a partir de luminosidade bolométrica (L☉) e Teff.
pub fn mv_from_lum_bol(lum_bol: f64, teff: f64) -> f64 {
    M_BOL_SUN - 2.5 * lum_bol.log10() - bolometric_correction_v(teff)
}

/// Raio (R☉) por Stefan–Boltzmann.
pub fn radius_from_lum_teff(lum_bol: f64, teff: f64) -> f64 {
    lum_bol.sqrt() * (TEFF_SUN / teff).powi(2)
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sun() {
        let bc = bolometric_correction_v(TEFF_SUN);
        assert!((bc + 0.07).abs() < 0.1, "BC sol = {bc}");
        let t = teff_from_bv(0.65);
        assert!((t - 5772.0).abs() < 200.0, "{t}");
        let l = lum_bol_from_mv(4.83, TEFF_SUN);
        assert!((l - 1.0).abs() < 0.1, "{l}");
        assert!((radius_from_lum_teff(1.0, TEFF_SUN) - 1.0).abs() < 1e-9);
        // BC de estrelas quentes e frias é bem negativo
        assert!(bolometric_correction_v(30000.0) < -2.5);
        assert!(bolometric_correction_v(3000.0) < -1.5);
    }
}
