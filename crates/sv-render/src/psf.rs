//! PSF física do modo telescópio (Instrument::Telescope): pupila tipo Hubble, |FFT|² policromática
//! por canal, em PIXELS DE TELA (equivale a uma câmera de f/número fixo: o tamanho da PSF não
//! depende do FOV). Calculada na CPU quando os parâmetros mudam (Tuning::psf_*).
//!
//! Pupila (unidades de raio R = D/2): abertura circular, obstrução central ε = 0.33, 4 hastes da
//! aranha (largura w = 1% de D) a `psf_spike_angle_deg` e 90° depois, 3 sapatas do primário
//! (círculos de raio 0.065 a 0.892 R, a 120°; valores aproximados do modelo TinyTim do HST).
//! Para cada λ de 380 a 720 nm (passo 20) a PSF monocromática é |FFT(pupila)|² numa grade de 1024²
//! com passo FIXO em λ_ref/D (λ_ref = 550 nm): o diâmetro da pupila em amostras vale
//! N·s·λ_ref/λ, então a mesma grade angular serve para todo λ e a PSF escala com λ (anéis e picos
//! coloridos e suaves depois da soma). Peso do canal c em λ: max(0, rgb_c(x̄ȳz̄(λ))) × Planck(λ,
//! 5772 K): a resposta sRGB do canal a um espectro solar (os lóbulos negativos das funções de
//! casamento sRGB não são fisicamente uma resposta e são cortados). A temperatura da estrela muda
//! pouco o peso DENTRO de cada canal, então uma PSF por canal serve para todas as cores.
//!
//! O que sai (frações da energia do canal, somam 1):
//! - textura 2D (disco ρ < R_t): a PSF de difração convoluída com o pixel (caixa de 1 px; a soma
//!   sobre os centros de pixel de qualquer posição sub-pixel é a integral) e amostrada a 1/4 px;
//!   inclui o núcleo de Airy, os anéis, o começo dos picos e as feições das sapatas;
//! - fora de R_t, por canal:
//!   - picos (4 braços): densidade linear D_c/(1 + (r/r1_c)²) por px de comprimento; é a envoltória
//!     de sinc²(π w u) da difração de Babinet por uma haste (constante até r1 = λ/(π w), depois
//!     1/r²; a integral de 0 a ∞ é a mesma de sinc²), com D_c = 2 L w²/A_p por λ/D (L = R(1 − ε),
//!     A_p = área da pupila). Total nos 4 braços ≈ área das hastes / área da pupila ≈ 1.9%;
//!   - asas radiais de difração B_c ρ⁻³ (envoltória de Airy) com a energia que sobra fora de R_t;
//! - halo de espalhamento (micro-rugosidade do espelho), em todo raio: fração f_h,c =
//!   f_h·(550/λ_c)² (espalhamento ∝ λ⁻²), perfil N_h (1 + (ρ/ρ_h)²)^(−α/2), α = 2.5, ρ_h = 2 λ/D.
//!   Com f_h = 0.06 a fração fora de 20 λ/D (~1″ no HST) é ~2%, da ordem do que sobra das curvas de
//!   energia circunscrita publicadas do WFC3/UVIS depois da difração (calibração aproximada).
use std::f32::consts::PI;

/// Entradas das tabelas radiais (envoltória e energia circunscrita da textura).
pub(crate) const PSF_TAB: usize = 64;
const N: usize = 1024;
/// Passo da grade angular em λ_ref/D.
const STEP_LD: f32 = 0.2;
const LAMBDA_REF: f32 = 550.0;
const EPS: f32 = 0.33;
const VANE_W: f32 = 0.01;
const HALO_ALPHA: f32 = 2.5;
const HALO_RHO_LD: f32 = 2.0;
/// Passo da textura em px e alcance máximo dela.
const TEXEL_PX: f32 = 0.25;
const R_TEX_MAX: f32 = 64.0;
/// Meia-largura (px) das faixas dos picos dentro da textura.
pub(crate) const STRIP_HW: f32 = 2.5;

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
    /// Tabelas radiais da textura (ver `build`): envoltória fora das faixas dos picos, energia no
    /// disco, envoltória e energia nas faixas, PSF_TAB entradas cada.
    pub tab: [[f32; 4]; 4 * PSF_TAB],
    pub rad_b: [f32; 3],
    pub spike_d: [f32; 3],
    pub spike_r1: [f32; 3],
    /// f_h,c · N_h (valor por px² no centro do halo).
    pub halo_n: [f32; 3],
    pub halo_rho: f32,
    /// Soma total (textura + fora de R_t + halo) por canal: deve dar 1.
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

/// Transmissão (0..1, supersample 4×4) da pupila na amostra (i, j) com diâmetro `dp` amostras.
fn pupil(i: usize, j: usize, dp: f32, ca: f32, sa: f32) -> f32 {
    let c = N as f32 / 2.0;
    let mut acc = 0u32;
    let pads: [(f32, f32); 3] = std::array::from_fn(|k| {
        let a = (90.0 + 120.0 * k as f32).to_radians();
        (0.892 * a.cos(), 0.892 * a.sin())
    });
    for sy in 0..4 {
        for sx in 0..4 {
            let x = (i as f32 - c + (sx as f32 + 0.5) / 4.0 - 0.5) * 2.0 / dp;
            let y = (j as f32 - c + (sy as f32 + 0.5) / 4.0 - 0.5) * 2.0 / dp;
            let r2 = x * x + y * y;
            if r2 > 1.0 || r2 < EPS * EPS {
                continue;
            }
            // Hastes nos eixos girados pelo ângulo (os picos saem nessas mesmas direções).
            let (u, v) = (x * ca + y * sa, -x * sa + y * ca);
            if u.abs() < VANE_W || v.abs() < VANE_W {
                continue;
            }
            // Sapatas, no referencial da pupila girada.
            if pads.iter().any(|&(px, py)| (u - px).powi(2) + (v - py).powi(2) < 0.065 * 0.065) {
                continue;
            }
            acc += 1;
        }
    }
    acc as f32 / 16.0
}

/// PSF de difração por canal na grade angular (passo STEP_LD λ_ref/D, centro em N/2), soma 1.
fn diffraction(angle_deg: f32) -> (Vec<[f32; 3]>, [f32; 3]) {
    let lambdas: Vec<f32> = (0..18).map(|k| 380.0 + 20.0 * k as f32).collect();
    // Pesos por canal: resposta sRGB × Planck 5772 K.
    let mut w: Vec<[f32; 3]> = lambdas
        .iter()
        .map(|&l| {
            let rgb = sv_core::color::xyz_to_linear_srgb(sv_core::color::cie_xyz_bar(l as f64));
            let p = planck(l as f64, 5772.0);
            [(rgb[0].max(0.0) * p) as f32, (rgb[1].max(0.0) * p) as f32, (rgb[2].max(0.0) * p) as f32]
        })
        .collect();
    let mut lam_eff = [0f32; 3];
    for c in 0..3 {
        let s: f32 = w.iter().map(|x| x[c]).sum();
        for (k, x) in w.iter_mut().enumerate() {
            x[c] /= s;
            lam_eff[c] += x[c] * lambdas[k];
        }
    }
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
                let (tw, w, lambdas) = (&tw, &w, &lambdas);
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
    (out, lam_eff)
}

/// FWHM (em λ_ref/D) do canal G, num corte entre os picos (ângulo + 22.5°).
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

impl Psf {
    pub fn build(p: PsfParams) -> Psf {
        // Ângulo da tuning: anti-horário na tela (y para cima); a grade e os shaders usam pixels
        // com y para baixo, onde ele vira horário.
        let ang = -p.angle_deg;
        let (grid, lam_eff) = diffraction(ang);
        let ld_px = p.fwhm_px.max(0.3) / fwhm_ld(&grid, ang);
        let g = STEP_LD * ld_px; // passo da grade em px
        let r_tex = R_TEX_MAX.min(0.9 * (N / 2) as f32 * g - 2.0).max(4.0);
        let half = (r_tex / TEXEL_PX).ceil() as usize;
        let n = 2 * half + 1;
        let fh: [f32; 3] = std::array::from_fn(|c| (p.halo_fraction * (LAMBDA_REF / lam_eff[c]).powi(2)).clamp(0.0, 0.5));

        // Pesos separáveis da caixa de 1 px sobre as células da grade, para cada texel.
        let cg = (N / 2) as f32;
        let weights: Vec<Vec<(usize, f32)>> = (0..n)
            .map(|k| {
                let x = (k as f32 - half as f32) * TEXEL_PX;
                let (a, b) = (x - 0.5, x + 0.5);
                let i0 = ((a / g + cg - 0.5).floor().max(0.0)) as usize;
                let i1 = ((b / g + cg + 0.5).ceil() as usize).min(N - 1);
                (i0..=i1)
                    .filter_map(|i| {
                        let (lo, hi) = ((i as f32 - cg - 0.5) * g, (i as f32 - cg + 0.5) * g);
                        let ov = (hi.min(b) - lo.max(a)).max(0.0) / g;
                        (ov > 0.0).then_some((i, ov))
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
                tex[ky * n + kx] = [s[0] * (1.0 - fh[0]), s[1] * (1.0 - fh[1]), s[2] * (1.0 - fh[2]), 0.0];
            }
        }

        // Tabelas radiais (os texels fora do disco R_t ficam zerados). Os 4 braços dos picos ficam em
        // FAIXAS de meia-largura STRIP_HW em volta dos eixos (coordenada "ao longo" a ≥ 0); a parte 0
        // (disco) só precisa ir até onde o resto (fora das faixas) fica visível, e cada braço desenha
        // a sua faixa como um retângulo fino. Tabelas, em ρ_k = k·R_t/(PSF_TAB − 1):
        //   0: envoltória fora das faixas (máximo para ρ ≥ ρ_k);
        //   1: energia no disco ρ ≤ ρ_k (integral da textura, texel² em px²);
        //   2: envoltória nas faixas (máximo para a ≥ ρ_k);
        //   3: energia nas faixas (4 braços) com a ≥ ρ_k.
        let dr = r_tex / (PSF_TAB - 1) as f32;
        let (sa, ca) = ang.to_radians().sin_cos();
        let dirs = [(ca, sa), (-sa, ca), (-ca, -sa), (sa, -ca)];
        let mut max_ns = [[0f32; 3]; PSF_TAB];
        let mut max_sp = [[0f32; 3]; PSF_TAB];
        let mut sum_disc = [[0f64; 3]; PSF_TAB];
        let mut sum_sp = [[0f64; 3]; PSF_TAB];
        for ky in 0..n {
            for kx in 0..n {
                let (x, y) = ((kx as f32 - half as f32) * TEXEL_PX, (ky as f32 - half as f32) * TEXEL_PX);
                let rho = (x * x + y * y).sqrt();
                let t = &mut tex[ky * n + kx];
                if rho >= r_tex {
                    *t = [0.0; 4];
                    continue;
                }
                let strip = dirs.iter().map(|&(ux, uy)| (x * ux + y * uy, (-x * uy + y * ux).abs())).find(|&(a, q)| a >= 0.0 && q < STRIP_HW);
                let b = ((rho / dr).ceil() as usize).min(PSF_TAB - 1);
                for c in 0..3 {
                    sum_disc[b][c] += (t[c] * TEXEL_PX * TEXEL_PX) as f64;
                }
                match strip {
                    Some((a, _)) => {
                        let k = ((a / dr) as usize).min(PSF_TAB - 1);
                        for c in 0..3 {
                            max_sp[k][c] = max_sp[k][c].max(t[c]);
                            sum_sp[k][c] += (t[c] * TEXEL_PX * TEXEL_PX) as f64;
                        }
                    }
                    None => {
                        let k = ((rho / dr) as usize).min(PSF_TAB - 1);
                        for c in 0..3 {
                            max_ns[k][c] = max_ns[k][c].max(t[c]);
                        }
                    }
                }
            }
        }
        let mut tab = [[0f32; 4]; 4 * PSF_TAB];
        let (mut run_ns, mut run_sp, mut cum_sp) = ([0f32; 3], [0f32; 3], [0f64; 3]);
        for k in (0..PSF_TAB).rev() {
            for c in 0..3 {
                run_ns[c] = run_ns[c].max(max_ns[k][c]);
                run_sp[c] = run_sp[c].max(max_sp[k][c]);
                cum_sp[c] += sum_sp[k][c];
                tab[k][c] = run_ns[c];
                tab[2 * PSF_TAB + k][c] = run_sp[c];
                tab[3 * PSF_TAB + k][c] = cum_sp[c] as f32;
            }
        }
        let mut cum = [0f64; 3];
        for k in 0..PSF_TAB {
            for c in 0..3 {
                cum[c] += sum_disc[k][c];
                tab[PSF_TAB + k][c] = cum[c] as f32;
            }
        }
        let ee_total: [f32; 3] = std::array::from_fn(|c| tab[2 * PSF_TAB - 1][c]);

        // Fora de R_t: picos (Babinet) + asas radiais com o resto da difração.
        let a_p = PI * (1.0 - EPS * EPS) - 4.0 * 2.0 * VANE_W * (1.0 - EPS) - 3.0 * PI * 0.065 * 0.065; // R = 1
        let l_vane = 1.0 - EPS;
        // Em unidades de D: L = (1 − ε)/2, w = VANE_W (a meia-largura em R vale a largura em D),
        // A_p/4. Densidade por λ/D por braço: 2 L w²/A_p.
        let d_ld = 2.0 * (l_vane / 2.0) * VANE_W * VANE_W / (a_p / 4.0);
        let mut spike_d = [0f32; 3];
        let mut spike_r1 = [0f32; 3];
        let mut rad_b = [0f32; 3];
        let mut halo_n = [0f32; 3];
        let mut norm = [0f32; 3];
        let halo_rho = HALO_RHO_LD * ld_px;
        let nh = (HALO_ALPHA - 2.0) / (2.0 * PI * halo_rho * halo_rho);
        for c in 0..3 {
            let ld_c = ld_px * lam_eff[c] / LAMBDA_REF;
            spike_d[c] = (1.0 - fh[c]) * d_ld / ld_c;
            spike_r1[c] = ld_c / (PI * VANE_W);
            let spike_out = 4.0 * spike_d[c] * spike_r1[c] * (0.5 * PI - (r_tex / spike_r1[c]).atan());
            let out = (1.0 - fh[c]) - ee_total[c];
            rad_b[c] = (out - spike_out).max(0.0) * r_tex / (2.0 * PI);
            halo_n[c] = fh[c] * nh;
            norm[c] = ee_total[c] + spike_out + 2.0 * PI * rad_b[c] / r_tex + fh[c];
        }
        Psf { params: p, tex, tex_n: n as u32, r_tex, lambda_d_px: ld_px, tab, rad_b, spike_d, spike_r1, halo_n, halo_rho, norm }
    }

    /// Bloco do UBO (psf[0..4]); ver psf.glsl.
    pub fn ubo(&self) -> [[f32; 4]; 6] {
        let (s, c) = (-self.params.angle_deg).to_radians().sin_cos();
        let v = |a: [f32; 3], w: f32| [a[0], a[1], a[2], w];
        [
            [self.r_tex, TEXEL_PX, self.tex_n as f32, self.halo_rho],
            [c, s, HALO_ALPHA, (PSF_TAB - 1) as f32 / self.r_tex],
            v(self.rad_b, 0.0),
            v(self.spike_d, 0.0),
            v(self.spike_r1, 0.0),
            v(self.halo_n, STRIP_HW),
        ]
    }
}

