//! Cor de corpo negro -> sRGB linear, normalizado para luminância Y = 1.
//! CIE 1931 2° aproximado pelo ajuste multi-lobo de Wyman, Sloan & Shirley (2013).

use std::sync::OnceLock;

fn g(x: f64, mu: f64, s1: f64, s2: f64) -> f64 {
    let s = if x < mu { s1 } else { s2 };
    let t = (x - mu) / s;
    (-0.5 * t * t).exp()
}

pub fn cie_xyz_bar(lambda_nm: f64) -> [f64; 3] {
    let l = lambda_nm;
    let x = 1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2);
    let y = 0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1);
    let z = 1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8);
    [x, y, z]
}

fn planck(lambda_nm: f64, t: f64) -> f64 {
    const C2: f64 = 1.438_777e7; // nm*K
    let l = lambda_nm;
    1.0 / (l.powi(5) * ((C2 / (l * t)).exp_m1()))
}

pub fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    [
        3.240_6 * x - 1.537_2 * y - 0.498_6 * z,
        -0.968_9 * x + 1.875_8 * y + 0.041_5 * z,
        0.055_7 * x - 0.204_0 * y + 1.057_0 * z,
    ]
}

pub fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Cor exata (integração espectral) do corpo negro, sRGB linear (iluminante D65), Y = 1.
/// Componentes fora do gamut são cortadas em 0 e a luminância renormalizada.
pub fn blackbody_rgb_exact(t_kelvin: f64) -> [f32; 3] {
    let mut xyz = [0.0f64; 3];
    let mut l = 360.0;
    while l <= 830.0 {
        let b = planck(l, t_kelvin);
        let c = cie_xyz_bar(l);
        for i in 0..3 {
            xyz[i] += b * c[i];
        }
        l += 1.0;
    }
    let rgb = xyz_to_linear_srgb([xyz[0] / xyz[1], 1.0, xyz[2] / xyz[1]]);
    let mut out = [rgb[0].max(0.0) as f32, rgb[1].max(0.0) as f32, rgb[2].max(0.0) as f32];
    let y = luminance(out);
    for c in &mut out {
        *c /= y;
    }
    out
}

const LUT_N: usize = 1024;
const T_MIN: f64 = 1000.0;
const T_MAX: f64 = 60000.0;

fn lut() -> &'static Vec<[f32; 3]> {
    static LUT: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..LUT_N)
            .map(|i| {
                let f = i as f64 / (LUT_N - 1) as f64;
                blackbody_rgb_exact(T_MIN * (T_MAX / T_MIN).powf(f))
            })
            .collect()
    })
}

/// Cor de corpo negro via tabela (rápido), sRGB linear D65, Y = 1.
pub fn blackbody_rgb(t_kelvin: f64) -> [f32; 3] {
    let t = t_kelvin.clamp(T_MIN, T_MAX);
    let f = (t / T_MIN).ln() / (T_MAX / T_MIN).ln() * (LUT_N - 1) as f64;
    let i = (f.floor() as usize).min(LUT_N - 2);
    let w = (f - i as f64) as f32;
    let l = lut();
    let (a, b) = (l[i], l[i + 1]);
    [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w]
}

/// Balanço de branco tipo câmera: divide pela cor de um corpo negro de referência
/// (ex.: 5772 K faz o Sol ficar branco) e renormaliza Y = 1. `None` = D65 puro.
pub fn white_balance(rgb: [f32; 3], reference_k: Option<f64>) -> [f32; 3] {
    let Some(tk) = reference_k else { return rgb };
    let w = blackbody_rgb(tk);
    let mut o = [rgb[0] / w[0], rgb[1] / w[1], rgb[2] / w[2]];
    let y = luminance(o);
    for c in &mut o {
        *c /= y;
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn colors_sane() {
        let sun = blackbody_rgb(5772.0);
        assert!((luminance(sun) - 1.0).abs() < 1e-3);
        assert!(sun[0] > sun[2], "Sol levemente quente em D65: {sun:?}");
        let hot = blackbody_rgb(30000.0);
        assert!(hot[2] > hot[0], "{hot:?}");
        let cool = blackbody_rgb(3000.0);
        assert!(cool[0] > 1.5 * cool[2], "{cool:?}");
        // ~6500 K deve ficar perto do branco D65
        let w = blackbody_rgb(6504.0);
        assert!((w[0] - w[2]).abs() < 0.12, "{w:?}");
        let wb = white_balance(sun, Some(5772.0));
        assert!((wb[0] - 1.0).abs() < 1e-3 && (wb[2] - 1.0).abs() < 1e-3);
    }
}

/// Número de entradas da LUT de cor indexada pelo código de temperatura.
pub const COLOR_LUT_N: usize = 256;

/// Balanço de branco padrão: câmera que vê o Sol (5772 K) como branco.
pub const DEFAULT_WHITE_K: Option<f64> = Some(5772.0);

/// LUT temperatura -> sRGB linear (Y = 1), 256 entradas. A entrada `i` corresponde ao código
/// de temperatura `i * 257` (ver `types::teff_code`); o shader interpola linearmente.
/// `white_ref_k`: `None` = D65 puro; `Some(T)` = corpo negro de temperatura T sai branco.
pub fn build_color_lut(white_ref_k: Option<f64>) -> [[f32; 4]; COLOR_LUT_N] {
    std::array::from_fn(|i| {
        let t = crate::types::teff_from_code((i * 257) as u16) as f64;
        let c = white_balance(blackbody_rgb(t), white_ref_k);
        [c[0], c[1], c[2], 1.0]
    })
}

#[cfg(test)]
mod lut_tests {
    use super::*;
    #[test]
    fn lut_sun_white() {
        let lut = build_color_lut(DEFAULT_WHITE_K);
        let code = crate::types::teff_code(5772.0) as f32 * (255.0 / 65535.0);
        let c = lut[code.round() as usize];
        assert!((c[0] - 1.0).abs() < 0.03 && (c[2] - 1.0).abs() < 0.03, "{c:?}");
        assert!(lut[0][0] > lut[0][2] && lut[255][2] > lut[255][0]);
    }
}
