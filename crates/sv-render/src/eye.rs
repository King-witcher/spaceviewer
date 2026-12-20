//! PSF do olho (Instrument::Eye): função de espalhamento de ofuscamento da CIE (equação completa de
//! Vos & van den Berg, CIE 135/1-6 1999), definida em ÂNGULO (graus) e convertida para pixels de
//! tela com a distância focal do quadro (o FOV real; aproximação plana ρ = F·θ):
//!
//!   p(θ) = [1 − 0.08(A/70)⁴]·[9.2·10⁶/(1 + (θ/0.0046)²)^1.5 + 1.5·10⁵/(1 + (θ/0.045)²)^1.5]
//!        + [1 + 1.6(A/70)⁴]·{400/(1 + (θ/0.1)²) + 3·10⁻⁸θ²
//!                            + p_g·[1300/(1 + (θ/0.1)²)^1.5 + 0.8/(1 + (θ/0.1)²)^0.5]}
//!        + 2.5·10⁻³ p_g                                                            [sr⁻¹]
//!
//! (A = idade em anos, p_g = pigmentação: 0 olhos muito escuros, 0.5 castanhos, 1 claros). Os dois
//! primeiros termos são o núcleo (~0.3′ e ~3′, 95% da luz); o resto é o ofuscamento (θ⁻²…θ⁻³ até
//! dezenas de graus). A integral sobre a esfera é renormalizada para 1 (a equação dá ~1).
//!
//! Desenho (shaders/psf.glsl, seção do olho): a parte INTERNA (peso 1 − W, W = smoothstep(0.5, 2.5,
//! ρ px)) vai num splat compacto (gaussiana ⊗ tenda de 1 px, energia e centróide exatos em qualquer
//! posição sub-pixel) com a mesma variância; a EXTERNA, p·W, é avaliada por pixel (2×2 amostras
//! perto do centro) até onde cai abaixo do corte, e o que fica abaixo do corte volta para o splat.
//! As tabelas dependem só da distância focal (e da idade/pigmentação) e são refeitas por quadro.

/// Entradas da tabela radial (log-espaçada em ρ).
pub(crate) const EYE_TAB: usize = 64;
const RHO0: f64 = 0.5;
const W0: f64 = 0.5;
const W1: f64 = 2.5;

/// Bloco do UBO: par[0] = (F_in, σ_g, ln ρ0, 1/ln γ); par[1] = (meia-largura da borda dos discos,
/// 1º k com ρ_k ≥ 2.5 px, C_out total, 0); tab[k] = (ln p(ρ_k) por px², C_out(ρ_k), 0, 0).
#[derive(Clone, Copy)]
pub(crate) struct EyeUbo {
    pub par: [[f32; 4]; 2],
    pub tab: [[f32; 4]; EYE_TAB],
}

impl EyeUbo {
    pub fn zero() -> EyeUbo {
        EyeUbo { par: [[0.0; 4]; 2], tab: [[0.0; 4]; EYE_TAB] }
    }
}

/// Equação completa de ofuscamento da CIE (sr⁻¹), θ em graus.
pub(crate) fn cie_glare(theta_deg: f64, age: f64, pig: f64) -> f64 {
    let a4 = (age / 70.0).powi(4);
    let q = |s: f64| 1.0 + (theta_deg / s) * (theta_deg / s);
    (1.0 - 0.08 * a4) * (9.2e6 / q(0.0046).powf(1.5) + 1.5e5 / q(0.045).powf(1.5))
        + (1.0 + 1.6 * a4) * (400.0 / q(0.1) + 3e-8 * theta_deg * theta_deg + pig * (1300.0 / q(0.1).powf(1.5) + 0.8 / q(0.1).sqrt()))
        + 2.5e-3 * pig
}

/// ∫ p(θ) dΩ (aproximação plana, até 90°), para a normalização.
fn cie_norm(age: f64, pig: f64) -> f64 {
    let (lo, hi) = (1e-6f64.ln(), 90f64.ln());
    let n = 6000;
    let h = (hi - lo) / n as f64;
    let mut s = 0.0;
    for i in 0..n {
        let th = (lo + (i as f64 + 0.5) * h).exp();
        let t = th.to_radians();
        // dΩ = 2π θ dθ, dθ = θ d(ln θ).
        s += cie_glare(th, age, pig) * 2.0 * std::f64::consts::PI * t * t * h;
    }
    s
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Tabelas do quadro: `focal` = px por radiano, `rho_max` = alcance máximo (px).
pub(crate) fn build(focal: f32, rho_max: f32, age: f32, pig: f32) -> EyeUbo {
    let (age, pig) = (age as f64, pig as f64);
    let f = focal.max(1.0) as f64;
    let norm = cie_norm(age, pig);
    // Densidade por px² normalizada, ρ em px.
    let p = |rho: f64| cie_glare((rho / f).to_degrees(), age, pig) / (f * f * norm);
    let two_pi = 2.0 * std::f64::consts::PI;
    // Parte interna (ρ < 2.5 px): energia e 2º momento (quadratura em ln ρ + o miolo ρ < 1e-4).
    let (mut f_in, mut m2) = (0.0, 0.0);
    {
        let (lo, hi) = ((1e-5f64).ln(), W1.ln());
        let n = 4000;
        let h = (hi - lo) / n as f64;
        f_in += p(0.0) * std::f64::consts::PI * 1e-10;
        for i in 0..n {
            let r = (lo + (i as f64 + 0.5) * h).exp();
            let w = p(r) * (1.0 - smoothstep(W0, W1, r)) * two_pi * r * r * h;
            f_in += w;
            m2 += w * r * r;
        }
    }
    let var_axis = if f_in > 0.0 { m2 / (2.0 * f_in) } else { 0.0 };
    let sigma = (var_axis + 1.0 / 12.0 - 1.0 / 6.0).max(1e-6).sqrt();
    // Tabela log-espaçada de ρ0 a ρ_max, com C_out(ρ) = ∫₀^ρ p·W 2πρ dρ.
    let rmax = (rho_max as f64).max(8.0);
    let lg = (rmax / RHO0).ln() / (EYE_TAB - 1) as f64;
    let mut tab = [[0f32; 4]; EYE_TAB];
    let mut cum = 0.0;
    let mut k_min = EYE_TAB - 1;
    for k in 0..EYE_TAB {
        let r = RHO0 * (lg * k as f64).exp();
        if k > 0 {
            let sub = 32;
            let h = lg / sub as f64;
            let l0 = RHO0.ln() + lg * (k - 1) as f64;
            for i in 0..sub {
                let rr = (l0 + (i as f64 + 0.5) * h).exp();
                cum += p(rr) * smoothstep(W0, W1, rr) * two_pi * rr * rr * h;
            }
        }
        if r >= W1 && k < k_min {
            k_min = k;
        }
        tab[k] = [p(r).max(1e-38).ln() as f32, cum as f32, 0.0, 0.0];
    }
    // Meia-largura da borda dos discos resolvidos: 1′ (o núcleo do olho), ≥ 1 px.
    let bw = (f * (1.0f64 / 60.0).to_radians()).max(1.0);
    EyeUbo {
        par: [[f_in as f32, sigma as f32, RHO0.ln() as f32, (1.0 / lg) as f32], [bw as f32, k_min as f32, cum as f32, 0.0]],
        tab,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energia_total() {
        // F_in + C_out até 90° = 1 (a normalização é a mesma integral).
        for &focal in &[300.0f32, 1247.0, 20000.0] {
            let u = build(focal, focal * std::f32::consts::FRAC_PI_2, 25.0, 0.5);
            let tot = u.par[0][0] + u.par[1][2];
            assert!((tot - 1.0).abs() < 2e-3, "focal {focal}: {tot}");
        }
    }
}
