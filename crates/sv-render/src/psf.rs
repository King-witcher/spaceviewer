//! PSF física do modo telescópio (Instrument::Telescope): pupila tipo Hubble, |FFT|² policromática
//! por canal, em PIXELS DE TELA (equivale a uma câmera de f/número fixo: o tamanho da PSF não
//! depende do FOV). Calculada na CPU quando os parâmetros mudam (Tuning::psf_*).
//!
//! Pupila (unidades de raio R = D/2): abertura circular, obstrução central ε = 0.33, 4 hastes da
//! aranha (largura w = 1% de D) a `psf_spike_angle_deg` e 90° depois, 3 sapatas do primário
//! (círculos de raio 0.065 a 0.892 R, a 120°; valores aproximados do modelo TinyTim do HST).
//! Peso do canal c em λ (380–720 nm, passo 5): max(0, rgb_c(x̄ȳz̄(λ))) × Planck(λ, 5772 K), a resposta
//! sRGB do canal a um espectro solar (os lóbulos negativos das funções de casamento sRGB não são
//! uma resposta física e são cortados). A temperatura da estrela muda pouco o peso DENTRO de cada
//! canal, então uma PSF por canal serve para todas as cores.
//!
//! Decomposição de Babinet: campo = FFT(pupila sem hastes) − FFT(hastes). O primeiro termo dá o
//! núcleo de Airy, os anéis e as feições das sapatas; o segundo, os picos. A interferência entre os
//! dois só existe onde ambos são fortes (o núcleo) e lá apenas tira a energia das hastes; então
//! textura = PSF sem hastes × (1 − f_s) e picos = f_s (f_s = área das hastes / área da pupila ≈ 2%;
//! o pico do núcleo sai exato em 1ª ordem). Os picos são analíticos em todo r ≥ 0 (não há faixa de
//! textura com o começo deles): o perfil é separável no referencial do braço,
//! - AO LONGO (r, px): por λ, sinc²(π r w/λ) da largura da haste (franjas com período P_λ = λ/w, ~100
//!   λ/D); a soma no canal com k = 1/λ de média k̄_c e desvio relativo σ_c (gaussiana) dá
//!   S_c(x) = [1 − cos(2πx)·exp(−2π²σ_c²x²)]/(2π²x²), x = r/P_c, P_c = 1/(w k̄_c): CONTAS coloridas
//!   ao longo do pico (nulos em r = k·P_c, ~137 px no verde) que se apagam com r (a fase k·r se
//!   espalha no passabanda); a envoltória é 1/(π²x²), como a de sinc²;
//! - TRANSVERSAL (q, px): por λ, |sinc(πq/ld) − ε sinc(πεq/ld)|² (as duas metades
//!   colineares da haste separadas pela obstrução), média no canal, convoluída com o pixel e com o
//!   borrão do detector (gaussiana σ_d: difusão de carga do CCD + jitter, ~0.4 px como no WFC3).
//!   O lóbulo lateral em ~1.5 λ/D (a "fenda dupla" das duas metades) tem ~40% do pico e, como
//!   escala com λ, desenhava linhas paralelas coloridas ao longo do pico, que as imagens reais do
//!   HST não mostram (drizzle, jitter e a pupila real o borram); fica a envoltória monótona do
//!   perfil (núcleo ~1.5–2 px a meia altura, flanco liso, borda externa mais vermelha).
//!
//! O que sai (frações da energia do canal, somam 1):
//! - textura 2D (disco ρ < R_t): PSF sem hastes ⊗ pixel (caixa de 1 px) ⊗ detector, amostrada a 1/4
//!   px (a soma sobre os centros de pixel de qualquer posição sub-pixel é a integral);
//! - picos: 4 braços com D_c·S_c(r/P_c) por px de comprimento, perfil transversal tabelado;
//! - asas radiais de difração B_c ρ⁻³ fora de R_t (envoltória de Airy), CONTÍNUAS com a média
//!   azimutal da textura na borda (sem degrau visível em R_t); a diferença entre a energia que sobra
//!   fora de R_t e a das asas vai para o halo (é ~0.1% da energia, ver `build`);
//! - halo de espalhamento (micro-rugosidade do espelho), em todo raio: fração f_h,c =
//!   f_h·(550/λ_c)² (espalhamento ∝ λ⁻²), perfil N_h (1 + (ρ/ρ_h)²)^(−α/2), α = 2.5, ρ_h = 2 λ/D.
//!   Com f_h = 0.06 a fração fora de 20 λ/D (~1″ no HST) é ~2%, da ordem do que sobra das curvas de
//!   energia circunscrita publicadas do WFC3/UVIS depois da difração (calibração aproximada).
use std::f32::consts::PI;

/// Entradas de cada tabela (radiais da textura, ao longo e transversal dos picos).
pub(crate) const PSF_TAB: usize = 64;
/// Nº de tabelas no UBO (ver `build`).
pub(crate) const PSF_TABLES: usize = 6;
/// Alcance (px) da tabela fina de energia circunscrita (núcleo; máscara dos discos resolvidos).
const EE_FINE_R: f32 = 16.0;
/// Meia-largura máxima (px) do perfil transversal dos picos.
const PROF_Q: f32 = 8.0;
/// Alcance (em períodos P_c) da tabela da integral ao longo dos picos; além dela, só a cauda
/// 1/(2π²x²) (exp(−2π²σ²x²) < 1% em x = 8).
const ALONG_X: f32 = 8.0;
const LAMBDA_STEP: f32 = 5.0;
const N: usize = 1024;
/// Passo da grade angular em λ_ref/D.
const STEP_LD: f32 = 0.2;
const LAMBDA_REF: f32 = 550.0;
const EPS: f32 = 0.33;
const VANE_W: f32 = 0.01;
const PAD_R: f32 = 0.065;
const PAD_AT: f32 = 0.892;
const HALO_ALPHA: f32 = 2.5;
const HALO_RHO_LD: f32 = 2.0;
/// Borrão do detector (px, σ da gaussiana): difusão de carga + jitter de apontamento.
const DETECTOR_SIGMA_PX: f64 = 0.4;
/// Passo da textura em px e alcance máximo dela.
const TEXEL_PX: f32 = 0.25;
const R_TEX_MAX: f32 = 64.0;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct PsfParams {
    pub fwhm_px: f32,
    pub angle_deg: f32,
    pub halo_fraction: f32,
}

/// PSF pronta para a GPU. Energia = fração por pixel (textura) ou por px² / px de comprimento.
pub(crate) struct Psf {
    pub params: PsfParams,
    /// RGBA32F, `tex_n`², texel `TEXEL_PX`, centro no texel (tex_n − 1)/2.
    pub tex: Vec<[f32; 4]>,
    pub tex_n: u32,
    /// Raio do disco da textura (px).
    pub r_tex: f32,
    /// λ_ref/D em px.
    pub lambda_d_px: f32,
    /// Tabelas (ver `build`), PSF_TAB entradas cada.
    pub tab: [[f32; 4]; PSF_TABLES * PSF_TAB],
    pub rad_b: [f32; 3],
    /// D_c: densidade de um braço em r = 0 (fração por px de comprimento, ÷ S_c(0)).
    pub spike_d: [f32; 3],
    /// P_c: período das contas ao longo dos picos (px).
    pub spike_p: [f32; 3],
    /// σ_c²: variância relativa do número de onda no canal.
    pub spike_s2: [f32; 3],
    /// f_h,c · N_h (valor por px² no centro do halo).
    pub halo_n: [f32; 3],
    pub halo_rho: f32,
    /// Soma total (textura + picos + asas + halo) por canal: deve dar 1.
    pub norm: [f32; 3],
}

#[derive(Clone, Copy)]
struct C32 {
    re: f32,
    im: f32,
}

fn fft_inplace(a: &mut [C32], tw: &[C32]) {
    let n = a.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let stride = n / len;
        for s in (0..n).step_by(len) {
            for k in 0..half {
                let w = tw[k * stride];
                let x = a[s + k + half];
                let t = C32 { re: x.re * w.re - x.im * w.im, im: x.re * w.im + x.im * w.re };
                let u = a[s + k];
                a[s + k] = C32 { re: u.re + t.re, im: u.im + t.im };
                a[s + k + half] = C32 { re: u.re - t.re, im: u.im - t.im };
            }
        }
        len *= 2;
    }
}

fn planck(l_nm: f64, t: f64) -> f64 {
    1.0 / (l_nm.powi(5) * (1.438_777e7 / (l_nm * t)).exp_m1())
}

/// erf (Abramowitz–Stegun 7.1.26, erro < 1.5e-7).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0 - t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429)))) * (-x * x).exp();
    y.copysign(x)
}

/// ∫ Φ(t/σ) dt (rampa ⊗ gaussiana): x·Φ(x/σ) + σ·φ(x/σ).
fn ramp(x: f64, s: f64) -> f64 {
    x * 0.5 * (1.0 + erf(x / (s * std::f64::consts::SQRT_2))) + s * (-0.5 * x * x / (s * s)).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Fração de uma célula [lo, hi] (energia uniforme) que cai no pixel de centro x, com o borrão
/// do detector: (caixa de 1 px ⊗ gaussiana σ_d) integrada na célula, ÷ largura da célula.
fn cell_weight(x: f64, lo: f64, hi: f64) -> f64 {
    let s = DETECTOR_SIGMA_PX;
    (ramp(x + 0.5 - lo, s) - ramp(x + 0.5 - hi, s) - ramp(x - 0.5 - lo, s) + ramp(x - 0.5 - hi, s)) / (hi - lo)
}

/// Transmissão (0..1, supersample 4×4) da pupila SEM as hastes na amostra (i, j) com diâmetro `dp`.
fn pupil(i: usize, j: usize, dp: f32, ca: f32, sa: f32) -> f32 {
    let c = N as f32 / 2.0;
    let mut acc = 0u32;
    let pads: [(f32, f32); 3] = std::array::from_fn(|k| {
        let a = (90.0 + 120.0 * k as f32).to_radians();
        (PAD_AT * a.cos(), PAD_AT * a.sin())
    });
    for sy in 0..4 {
        for sx in 0..4 {
            let x = (i as f32 - c + (sx as f32 + 0.5) / 4.0 - 0.5) * 2.0 / dp;
            let y = (j as f32 - c + (sy as f32 + 0.5) / 4.0 - 0.5) * 2.0 / dp;
            let r2 = x * x + y * y;
            if r2 > 1.0 || r2 < EPS * EPS {
                continue;
            }
            // Sapatas, no referencial da pupila girada (o mesmo das hastes).
            let (u, v) = (x * ca + y * sa, -x * sa + y * ca);
            if pads.iter().any(|&(px, py)| (u - px).powi(2) + (v - py).powi(2) < PAD_R * PAD_R) {
                continue;
            }
            acc += 1;
        }
    }
    acc as f32 / 16.0
}

/// Espectro dos canais: λ (nm), pesos por canal (somam 1), λ efetivo e (1/k̄, σ_k/k̄) do número de onda.
struct Spectrum {
    lambdas: Vec<f32>,
    w: Vec<[f32; 3]>,
    lam_eff: [f32; 3],
    lam_k: [f32; 3],
    sigma_k: [f32; 3],
}

fn spectrum() -> Spectrum {
    let lambdas: Vec<f32> = (0..=((720.0 - 380.0) / LAMBDA_STEP) as usize).map(|k| 380.0 + LAMBDA_STEP * k as f32).collect();
    let mut w: Vec<[f32; 3]> = lambdas
        .iter()
        .map(|&l| {
            let rgb = sv_core::color::xyz_to_linear_srgb(sv_core::color::cie_xyz_bar(l as f64));
            let p = planck(l as f64, 5772.0);
            [(rgb[0].max(0.0) * p) as f32, (rgb[1].max(0.0) * p) as f32, (rgb[2].max(0.0) * p) as f32]
        })
        .collect();
    let (mut lam_eff, mut lam_k, mut sigma_k) = ([0f32; 3], [0f32; 3], [0f32; 3]);
    for c in 0..3 {
        let s: f32 = w.iter().map(|x| x[c]).sum();
        let (mut k1, mut k2) = (0f64, 0f64);
        for (i, x) in w.iter_mut().enumerate() {
            x[c] /= s;
            lam_eff[c] += x[c] * lambdas[i];
            let k = 1.0 / lambdas[i] as f64;
            k1 += x[c] as f64 * k;
            k2 += x[c] as f64 * k * k;
        }
        lam_k[c] = (1.0 / k1) as f32;
        sigma_k[c] = ((k2 - k1 * k1).max(0.0).sqrt() / k1) as f32;
    }
    Spectrum { lambdas, w, lam_eff, lam_k, sigma_k }
}

/// PSF de difração (pupila sem hastes) por canal na grade angular (passo STEP_LD λ_ref/D, centro
/// em N/2), soma 1. Para cada λ a PSF monocromática é |FFT(pupila)|² numa grade de 1024² com passo
/// FIXO em λ_ref/D: o diâmetro da pupila em amostras vale N·s·λ_ref/λ, então a mesma grade angular
/// serve para todo λ e a PSF escala com λ (anéis coloridos e suaves depois da soma).
fn diffraction(angle_deg: f32, sp: &Spectrum) -> Vec<[f32; 3]> {
    let lambdas = &sp.lambdas;
    let tw: Vec<C32> = (0..N / 2)
        .map(|k| {
            let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
            C32 { re: a.cos() as f32, im: a.sin() as f32 }
        })
        .collect();
    let (sa, ca) = angle_deg.to_radians().sin_cos();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(lambdas.len());
    let mut out = vec![[0f32; 3]; N * N];
    let chunks: Vec<Vec<usize>> = (0..threads).map(|t| (t..lambdas.len()).step_by(threads).collect()).collect();
    let partial: Vec<Vec<[f32; 3]>> = std::thread::scope(|sc| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|ks| {
                let (tw, w) = (&tw, &sp.w);
                sc.spawn(move || {
                    let mut acc = vec![[0f32; 3]; N * N];
                    let mut a = vec![C32 { re: 0.0, im: 0.0 }; N * N];
                    let mut col = vec![C32 { re: 0.0, im: 0.0 }; N];
                    for &k in ks {
                        let dp = N as f32 * STEP_LD * LAMBDA_REF / lambdas[k];
                        a.iter_mut().for_each(|x| *x = C32 { re: 0.0, im: 0.0 });
                        let lo = (N as f32 / 2.0 - dp / 2.0 - 2.0).max(0.0) as usize;
                        let hi = ((N as f32 / 2.0 + dp / 2.0 + 2.0) as usize).min(N);
                        for j in lo..hi {
                            for i in lo..hi {
                                a[j * N + i].re = pupil(i, j, dp, ca, sa);
                            }
                            fft_inplace(&mut a[j * N..(j + 1) * N], tw);
                        }
                        for i in 0..N {
                            for j in 0..N {
                                col[j] = a[j * N + i];
                            }
                            fft_inplace(&mut col, tw);
                            for j in 0..N {
                                a[j * N + i] = col[j];
                            }
                        }
                        let total: f64 = a.iter().map(|x| (x.re * x.re + x.im * x.im) as f64).sum();
                        let inv = (1.0 / total) as f32;
                        for j in 0..N {
                            let jj = (j + N / 2) % N;
                            for i in 0..N {
                                let x = a[j * N + i];
                                let p = (x.re * x.re + x.im * x.im) * inv;
                                let o = &mut acc[jj * N + (i + N / 2) % N];
                                for c in 0..3 {
                                    o[c] += w[k][c] * p;
                                }
                            }
                        }
                    }
                    acc
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("thread da PSF")).collect()
    });
    for p in &partial {
        for (o, x) in out.iter_mut().zip(p) {
            for c in 0..3 {
                o[c] += x[c];
            }
        }
    }
    out
}

/// FWHM (em λ_ref/D) do canal G, num corte entre as sapatas (ângulo + 22.5°).
fn fwhm_ld(g: &[[f32; 3]], angle_deg: f32) -> f32 {
    let c = (N / 2) as f32;
    let (s, co) = (angle_deg + 22.5).to_radians().sin_cos();
    let at = |r: f32| {
        let (x, y) = (c + r * co / STEP_LD, c + r * s / STEP_LD);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let v = |i: f32, j: f32| g[j as usize * N + i as usize][1];
        v(x0, y0) * (1.0 - fx) * (1.0 - fy) + v(x0 + 1.0, y0) * fx * (1.0 - fy) + v(x0, y0 + 1.0) * (1.0 - fx) * fy + v(x0 + 1.0, y0 + 1.0) * fx * fy
    };
    let peak = at(0.0);
    let mut r = 0.0;
    while r < 3.0 && at(r) > 0.5 * peak {
        r += 0.002;
    }
    2.0 * r
}

/// Perfil ao longo dos picos, média espectral de sinc² (ver o cabeçalho): S(x) com s2 = σ².
pub(crate) fn along(x: f64, s2: f64) -> f64 {
    let pi2 = std::f64::consts::PI * std::f64::consts::PI;
    if x < 0.02 {
        return (1.0 + s2) - pi2 * x * x * (1.0 / 3.0 + 2.0 * s2 + s2 * s2);
    }
    (1.0 - (2.0 * std::f64::consts::PI * x).cos() * (-2.0 * pi2 * s2 * x * x).exp()) / (2.0 * pi2 * x * x)
}

/// Perfil TRANSVERSAL dos picos por canal (por px; ∫ de −PROF_Q a PROF_Q = 1) nos pontos
/// q_k = k·PROF_Q/(PSF_TAB − 1): média espectral de |sinc(πq/ld) − ε sinc(πεq/ld)|² (normalizada
/// por λ: cada λ leva a mesma fração da energia), ⊗ pixel ⊗ detector, envoltória monótona.
fn cross_profile(sp: &Spectrum, ld_px: f32) -> [[f64; 3]; PSF_TAB] {
    let h = 0.01f64;
    let qmax = PROF_Q as f64 + 4.0;
    let m = (qmax / h) as i64;
    let mono = |q: f64, ld: f64| -> f64 {
        let a = std::f64::consts::PI * q / ld;
        let s = |x: f64| if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
        let f = s(a) - EPS as f64 * s(EPS as f64 * a);
        f * f / ld // ∫ f²(q/ld) dq ∝ ld
    };
    let mut raw = vec![[0f64; 3]; (2 * m + 1) as usize];
    for (i, r) in raw.iter_mut().enumerate() {
        let q = (i as i64 - m) as f64 * h;
        for (k, &l) in sp.lambdas.iter().enumerate() {
            let v = mono(q, (ld_px * l / LAMBDA_REF) as f64);
            for c in 0..3 {
                r[c] += sp.w[k][c] as f64 * v;
            }
        }
    }
    // Núcleo pixel ⊗ detector em passos de h (pesos de célula, somam 1).
    let kr = ((0.5 + 5.0 * DETECTOR_SIGMA_PX) / h) as i64;
    let ker: Vec<f64> = (-kr..=kr).map(|t| cell_weight(t as f64 * h, -0.5 * h, 0.5 * h) * h).collect();
    let dq = PROF_Q as f64 / (PSF_TAB - 1) as f64;
    let mut out = [[0f64; 3]; PSF_TAB];
    for (k, o) in out.iter_mut().enumerate() {
        let i0 = (k as f64 * dq / h).round() as i64 + m;
        for (t, &kw) in ker.iter().enumerate() {
            let i = i0 + t as i64 - kr;
            if i >= 0 && (i as usize) < raw.len() {
                for c in 0..3 {
                    o[c] += kw * raw[i as usize][c];
                }
            }
        }
    }
    // Envoltória monótona (máximo para |q'| ≥ q): o lóbulo lateral da haste partida pela
    // obstrução (~1.5 λ/D, ~40% do pico) vira um flanco liso em vez de linhas paralelas coloridas
    // (ver o cabeçalho); a normalização vem depois, em `build`.
    for k in (0..PSF_TAB - 1).rev() {
        for c in 0..3 {
            out[k][c] = out[k][c].max(out[k + 1][c]);
        }
    }
    out
}

impl Psf {
    pub fn build(p: PsfParams) -> Psf {
        // Ângulo da tuning: anti-horário na tela (y para cima); a grade e os shaders usam pixels
        // com y para baixo, onde ele vira horário.
        let ang = -p.angle_deg;
        let sp = spectrum();
        let grid = diffraction(ang, &sp);
        let ld_px = p.fwhm_px.max(0.3) / fwhm_ld(&grid, ang);
        let g = STEP_LD * ld_px; // passo da grade em px
        let r_tex = R_TEX_MAX.min(0.9 * (N / 2) as f32 * g - 2.0).max(4.0);
        let half = (r_tex / TEXEL_PX).ceil() as usize;
        let n = 2 * half + 1;
        let fh: [f32; 3] = std::array::from_fn(|c| (p.halo_fraction * (LAMBDA_REF / sp.lam_eff[c]).powi(2)).clamp(0.0, 0.5));
        // Fração nos picos: área das hastes / área da pupila (R = 1; a sapata a 90° fica sobre uma
        // haste e a sobreposição é descontada).
        let a_open = PI * (1.0 - EPS * EPS) - 3.0 * PI * PAD_R * PAD_R;
        let a_vane = 8.0 * VANE_W * (1.0 - EPS) - 2.0 * VANE_W * 2.0 * PAD_R;
        let f_s = a_vane / (a_open - a_vane);
        let scale: [f32; 3] = std::array::from_fn(|c| (1.0 - f_s) * (1.0 - fh[c]));

        // Pesos separáveis (pixel ⊗ detector) sobre as células da grade, para cada texel.
        let cg = (N / 2) as f32;
        let reach = 0.5 + 5.0 * DETECTOR_SIGMA_PX as f32;
        let weights: Vec<Vec<(usize, f32)>> = (0..n)
            .map(|k| {
                let x = (k as f32 - half as f32) * TEXEL_PX;
                let (a, b) = (x - reach, x + reach);
                let i0 = ((a / g + cg - 0.5).floor().max(0.0)) as usize;
                let i1 = ((b / g + cg + 0.5).ceil() as usize).min(N - 1);
                (i0..=i1)
                    .filter_map(|i| {
                        let (lo, hi) = ((i as f32 - cg - 0.5) * g, (i as f32 - cg + 0.5) * g);
                        let w = cell_weight(x as f64, lo as f64, hi as f64) as f32;
                        (w > 0.0).then_some((i, w))
                    })
                    .collect()
            })
            .collect();
        // Passe horizontal só nas linhas da grade que a textura usa.
        let j0 = weights[0].first().map(|x| x.0).unwrap_or(0);
        let j1 = weights[n - 1].last().map(|x| x.0).unwrap_or(N - 1);
        let mut hpass = vec![[0f32; 3]; (j1 - j0 + 1) * n];
        for j in j0..=j1 {
            for (k, wk) in weights.iter().enumerate() {
                let mut s = [0f32; 3];
                for &(i, w) in wk {
                    let v = grid[j * N + i];
                    for c in 0..3 {
                        s[c] += w * v[c];
                    }
                }
                hpass[(j - j0) * n + k] = s;
            }
        }
        let mut tex = vec![[0f32; 4]; n * n];
        for (ky, wy) in weights.iter().enumerate() {
            for kx in 0..n {
                let mut s = [0f32; 3];
                for &(j, w) in wy {
                    let v = hpass[(j - j0) * n + kx];
                    for c in 0..3 {
                        s[c] += w * v[c];
                    }
                }
                tex[ky * n + kx] = [s[0] * scale[0], s[1] * scale[1], s[2] * scale[2], 0.0];
            }
        }

        // Tabelas radiais da textura (texels fora do disco R_t zerados), em ρ_k = k·R_t/(PSF_TAB − 1):
        //   0: envoltória (máximo para ρ ≥ ρ_k);
        //   1: energia no disco ρ ≤ ρ_k (integral da textura, texel² em px²);
        //   5: energia no disco ρ ≤ k·EE_FINE_R/(PSF_TAB − 1) (fina, para o núcleo).
        // Média azimutal na borda (ρ ∈ [0.85, 1)·R_t, ponderada por ρ³) para as asas contínuas.
        let dr = r_tex / (PSF_TAB - 1) as f32;
        let dr_f = EE_FINE_R / (PSF_TAB - 1) as f32;
        let mut max_r = [[0f32; 3]; PSF_TAB];
        let mut sum_disc = [[0f64; 3]; PSF_TAB];
        let mut sum_fine = [[0f64; 3]; PSF_TAB];
        let (mut edge, mut edge_n) = ([0f64; 3], 0u32);
        for ky in 0..n {
            for kx in 0..n {
                let (x, y) = ((kx as f32 - half as f32) * TEXEL_PX, (ky as f32 - half as f32) * TEXEL_PX);
                let rho = (x * x + y * y).sqrt();
                let t = &mut tex[ky * n + kx];
                if rho >= r_tex {
                    *t = [0.0; 4];
                    continue;
                }
                let b = ((rho / dr).ceil() as usize).min(PSF_TAB - 1);
                let k = ((rho / dr) as usize).min(PSF_TAB - 1);
                let edge_ring = rho >= 0.85 * r_tex;
                if edge_ring {
                    edge_n += 1;
                }
                for c in 0..3 {
                    sum_disc[b][c] += (t[c] * TEXEL_PX * TEXEL_PX) as f64;
                    if rho <= EE_FINE_R {
                        sum_fine[((rho / dr_f).ceil() as usize).min(PSF_TAB - 1)][c] += (t[c] * TEXEL_PX * TEXEL_PX) as f64;
                    }
                    max_r[k][c] = max_r[k][c].max(t[c]);
                    if edge_ring {
                        edge[c] += (t[c] * rho * rho * rho) as f64;
                    }
                }
            }
        }
        let mut tab = [[0f32; 4]; PSF_TABLES * PSF_TAB];
        let mut run = [0f32; 3];
        for k in (0..PSF_TAB).rev() {
            for c in 0..3 {
                run[c] = run[c].max(max_r[k][c]);
                tab[k][c] = run[c];
            }
        }
        let (mut cum, mut cum_f) = ([0f64; 3], [0f64; 3]);
        for k in 0..PSF_TAB {
            for c in 0..3 {
                cum[c] += sum_disc[k][c];
                tab[PSF_TAB + k][c] = cum[c] as f32;
                cum_f[c] += sum_fine[k][c];
                tab[5 * PSF_TAB + k][c] = cum_f[c] as f32;
            }
        }
        let ee_total: [f32; 3] = std::array::from_fn(|c| tab[2 * PSF_TAB - 1][c]);

        // Picos ao longo: tabela 2 = energia de UM braço em [0, x_k·P_c], x_k = k·ALONG_X/(PSF_TAB − 1)
        // (fração do canal); a densidade é D_c·S_c(r/P_c), com D_c tal que o braço inteiro leve
        // f_s(1 − f_h,c)/4.
        let mut spike_d = [0f32; 3];
        let mut spike_p = [0f32; 3];
        let mut spike_s2 = [0f32; 3];
        let pi2 = (PI * PI) as f64;
        for c in 0..3 {
            let s2 = (sp.sigma_k[c] as f64).powi(2);
            let pc = ld_px * sp.lam_k[c] / LAMBDA_REF / VANE_W;
            // Integral de S por Simpson em cada intervalo da tabela.
            let dx = ALONG_X as f64 / (PSF_TAB - 1) as f64;
            let mut c_x = vec![0f64; PSF_TAB];
            for k in 1..PSF_TAB {
                let m = 32;
                let (a, h) = ((k - 1) as f64 * dx, dx / m as f64);
                let mut s = along(a, s2) + along(a + dx, s2);
                for i in 1..m {
                    s += along(a + i as f64 * h, s2) * if i % 2 == 1 { 4.0 } else { 2.0 };
                }
                c_x[k] = c_x[k - 1] + s * h / 3.0;
            }
            let c_inf = c_x[PSF_TAB - 1] + 1.0 / (2.0 * pi2 * ALONG_X as f64);
            let arm = (f_s * (1.0 - fh[c])) as f64 / 4.0;
            for k in 0..PSF_TAB {
                tab[2 * PSF_TAB + k][c] = (arm * c_x[k] / c_inf) as f32;
            }
            spike_d[c] = (arm / (pc as f64 * c_inf)) as f32;
            spike_p[c] = pc;
            spike_s2[c] = s2 as f32;
        }

        // Picos transversal: tabela 3 = perfil P_c(|q|) (.a = envoltória: máximo de max_c P_c para
        // |q'| ≥ q_k), tabela 4 = ∫ de −q_k a q_k.
        let prof = cross_profile(&sp, ld_px);
        let dq = PROF_Q / (PSF_TAB - 1) as f32;
        let mut cumq = [[0f64; 3]; PSF_TAB];
        for k in 1..PSF_TAB {
            for c in 0..3 {
                cumq[k][c] = cumq[k - 1][c] + (prof[k - 1][c] + prof[k][c]) * dq as f64; // 2 lados × meio trapézio
            }
        }
        let mut env = 0f32;
        for k in (0..PSF_TAB).rev() {
            for c in 0..3 {
                let total = cumq[PSF_TAB - 1][c].max(1e-30);
                tab[3 * PSF_TAB + k][c] = (prof[k][c] / total) as f32;
                tab[4 * PSF_TAB + k][c] = (cumq[k][c] / total) as f32;
                env = env.max(tab[3 * PSF_TAB + k][c]);
            }
            tab[3 * PSF_TAB + k][3] = env;
        }

        // Asas B_c ρ⁻³ contínuas com a borda da textura; o que sobra da difração fora de R_t (ou o
        // que falta) vai para o halo, que fica com f_h,c + δ_c.
        let mut rad_b = [0f32; 3];
        let mut halo_n = [0f32; 3];
        let mut norm = [0f32; 3];
        let halo_rho = HALO_RHO_LD * ld_px;
        let nh = (HALO_ALPHA - 2.0) / (2.0 * PI * halo_rho * halo_rho);
        for c in 0..3 {
            rad_b[c] = (edge[c] / edge_n.max(1) as f64) as f32;
            let out = scale[c] - ee_total[c];
            let wings = 2.0 * PI * rad_b[c] / r_tex;
            let fh_c = (fh[c] + out - wings).max(0.0);
            halo_n[c] = fh_c * nh;
            norm[c] = ee_total[c] + wings + f_s * (1.0 - fh[c]) + fh_c;
        }
        Psf { params: p, tex, tex_n: n as u32, r_tex, lambda_d_px: ld_px, tab, rad_b, spike_d, spike_p, spike_s2, halo_n, halo_rho, norm }
    }

    /// Bloco do UBO (psf[0..7]); ver psf.glsl.
    pub fn ubo(&self) -> [[f32; 4]; 7] {
        let (s, c) = (-self.params.angle_deg).to_radians().sin_cos();
        let v = |a: [f32; 3], w: f32| [a[0], a[1], a[2], w];
        [
            [self.r_tex, TEXEL_PX, self.tex_n as f32, self.halo_rho],
            [c, s, HALO_ALPHA, (PSF_TAB - 1) as f32 / self.r_tex],
            v(self.rad_b, PROF_Q),
            v(self.spike_d, self.params.fwhm_px),
            v(self.spike_p, ALONG_X),
            v(self.halo_n, 0.0),
            v(self.spike_s2, 0.0),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// O halo absorve a diferença entre as asas contínuas e a energia que sobra fora de R_t: ela
    /// tem de ser pequena (senão as asas estariam mal calibradas) e a soma dá 1.
    #[test]
    fn normalizacao_e_bordas() {
        let p = Psf::build(PsfParams { fwhm_px: 1.3, angle_deg: 45.0, halo_fraction: 0.06 });
        for c in 0..3 {
            assert!((p.norm[c] - 1.0).abs() < 1e-3, "norma {:?}", p.norm);
        }
        let halo_frac = p.halo_n[1] / ((HALO_ALPHA - 2.0) / (2.0 * PI * p.halo_rho * p.halo_rho));
        eprintln!("halo G = {halo_frac:.4} (f_h = 0.06), B = {:?}, D = {:?}, P = {:?}, σ² = {:?}", p.rad_b, p.spike_d, p.spike_p, p.spike_s2);
        assert!((halo_frac - 0.06).abs() < 0.01);
    }

    #[test]
    fn perfil_ao_longo() {
        // σ = 0: sinc²; nulos em x inteiro, envoltória 1/(π²x²).
        assert!((along(0.0, 0.0) - 1.0).abs() < 1e-9);
        assert!(along(1.0, 0.0) < 1e-9);
        assert!((along(0.5, 0.0) - 4.0 / (PI as f64 * PI as f64)).abs() < 1e-6);
        // Série e fórmula batem na troca.
        assert!((along(0.0199, 0.004) - along(0.0201, 0.004)).abs() < 1e-4);
    }
}
