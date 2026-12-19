//! Modelo analítico da Via Láctea: densidade estelar por população e poeira, em FORMA FECHADA.
//!
//! Tudo aqui é espelhado em `glsl/galaxy_model.glsl` (mesmas constantes, mesmas fórmulas, f32).
//! Um teste compara as constantes dos dois lados. Referencial de mundo: centro galáctico na
//! origem, disco no plano XY, Sol em [`sv_core::frame::SUN_POS`] (−X), rotação horária vista do
//! polo norte (+Z) — o Sol anda para +Y.
//!
//! Populações (índices `POP_*`):
//! * disco fino em 3 faixas de idade (jovem 0–0.15 Gyr, intermediário 0.15–2 Gyr, velho 2–10 Gyr)
//!   com escalas verticais crescentes e modulação por 4 braços espirais logarítmicos (forte nas
//!   jovens, fraca nas velhas) mais o Braço Local;
//! * disco espesso, bojo/barra triaxial (Dwek et al. 1995, modelo G2) e halo achatado r⁻³.

use std::sync::OnceLock;

use glam::DVec3;
use sv_core::frame::SUN_POS;

pub const N_POP: usize = 6;
pub const POP_THIN_YOUNG: usize = 0;
pub const POP_THIN_MID: usize = 1;
pub const POP_THIN_OLD: usize = 2;
pub const POP_THICK: usize = 3;
pub const POP_BULGE: usize = 4;
pub const POP_HALO: usize = 5;
pub const POP_NAMES: [&str; N_POP] = ["thin_young", "thin_mid", "thin_old", "thick", "bulge", "halo"];
/// Número de populações de disco (separáveis em xy × z): as 4 primeiras.
pub const N_DISK: usize = 4;

/// Raio galactocêntrico do Sol (pc).
pub const R0: f64 = 8178.0;
/// Densidade estelar total junto ao Sol (estrelas/pc³; ≥ 0.08 M☉ + anãs brancas).
pub const RHO_SUN: f64 = 0.100;
/// Fração da densidade local no disco espesso e no halo.
pub const THICK_LOCAL_FRAC: f64 = 0.10;
pub const HALO_LOCAL_FRAC: f64 = 0.005;

/// Comprimento de escala radial do disco fino e do espesso (pc).
pub const THIN_RD: f64 = 2600.0;
pub const THICK_RD: f64 = 2000.0;
/// Alturas de escala (pc): fino jovem, intermediário, velho, espesso.
pub const DISK_HZ: [f64; N_DISK] = [65.0, 150.0, 300.0, 900.0];
/// Peso relativo em coluna (estrelas por pc² em R0, média azimutal) das 3 faixas do disco fino:
/// ∝ estrelas formadas em cada faixa de idade (taxa de formação × duração).
pub const THIN_COLUMN_W: [f64; 3] = [0.15 * 0.45, 1.85 * 1.0, 8.0];
/// Buraco central das populações jovens: fator `1 − h·exp(−(R/R_HOLE)²)`.
pub const THIN_HOLE: [f64; 3] = [0.92, 0.75, 0.0];
pub const R_HOLE: f64 = 3000.0;

/// Braços espirais: 4 braços logarítmicos, pitch 12.8° (tan = 0.2272). Fase ψ = φ − ln(R/R0)/tan p − φ0;
/// cristas em ψ = k·π/2. φ0 põe Sagitário a 7.0 kpc e Perseu a 10.0 kpc na linha Sol–centro.
pub const ARM_INV_TAN_PITCH: f64 = 1.0 / 0.2272;
pub const ARM_PHI0: f64 = 0.6846;
/// Amplitude da modulação (0 = nenhuma, 1 = tudo nos braços) e forma cos^(2n)(2ψ), n = 3, 2, 1.
pub const ARM_AMP: [f64; 3] = [0.93, 0.35, 0.12];
/// 1/média azimutal de cos⁶, cos⁴, cos².
pub const ARM_INV_MEAN: [f64; 3] = [16.0 / 5.0, 8.0 / 3.0, 2.0];
/// Os braços nascem nas pontas da barra e somem no disco externo.
pub const ARM_R_IN0: f64 = 2800.0;
pub const ARM_R_IN1: f64 = 4300.0;
pub const ARM_R_OUT0: f64 = 14000.0;
pub const ARM_R_OUT1: f64 = 19000.0;
/// Braço Local (Órion): segmento de espiral (pitch 11.5°) que passa `LOCAL_ARM_R` no azimute do Sol.
pub const LOCAL_ARM_R: f64 = 8400.0;
pub const LOCAL_ARM_INV_TAN: f64 = 1.0 / 0.2035;
pub const LOCAL_ARM_SIN: f64 = 0.1994;
pub const LOCAL_ARM_W: f64 = 320.0;
pub const LOCAL_ARM_PHI_C: f64 = -0.05;
pub const LOCAL_ARM_PHI_SIG: f64 = 0.33;
pub const LOCAL_ARM_AMP: [f64; 3] = [1.2, 0.25, 0.05];

/// Bojo/barra (G2 de Dwek+95): ρ ∝ exp(−r_s²/2), r_s⁴ = ((x'/x0)² + (y'/y0)²)² + (z/z0)⁴.
/// Eixo maior a 27° da linha Sol–centro, ponta próxima em longitudes positivas (+Y).
pub const BULGE_X0: f64 = 1500.0;
pub const BULGE_Y0: f64 = 600.0;
pub const BULGE_Z0: f64 = 420.0;
pub const BAR_COS: f64 = 0.891_006_524_188_367_9; // cos 27°
pub const BAR_SIN: f64 = -0.453_990_499_739_546_8; // sin(−27°)
/// Número total de estrelas do bojo (≈ 1.4e10 M☉).
pub const BULGE_N_STARS: f64 = 3.2e10;

/// Halo: ρ ∝ (r_q² + r_c²)^(−3/2), r_q² = x² + y² + (z/q)².
pub const HALO_Q: f64 = 0.65;
pub const HALO_RC: f64 = 1000.0;

/// Poeira: A_V por parsec. Disco exponencial fino com borda (flare) e buraco central, mais
/// concentrado nos braços, mais um disco nuclear, com ruído log-normal de média 1:
///
/// ```text
/// A_V/pc = ([a0·exp(−(R−R0)/RD)·buraco(R)·braços + NUC·exp(−R²/R_NUC²)] · exp(−|z|/h(R))
///           + nuvens próximas) · ruído
/// h(R) = DUST_HZ · exp((R − R0)/DUST_R_FLARE)
/// ```
///
/// Calibrada contra a EXTINÇÃO observada (não contra o brilho do céu); os alvos e o que o modelo
/// dá estão em `examples/diagnostics.rs` (`dust_targets`):
/// * plano junto ao Sol ~0.7–1.0 mag/kpc em 1–3 kpc (valor clássico; p.ex. Whittet, "Dust in
///   the Galactic Environment"; mapas 3D de Green+2019/Lallement+2019 dão a mesma ordem com
///   grande dispersão entre linhas de visada);
/// * coluna até os polos A_V ~0.05–0.1 (Schlegel, Finkbeiner & Davis 1998: E(B−V) ≈ 0.01–0.03
///   nos polos) e ~cosec|b| longe do plano (A_V(|b|=30°) ~0.1–0.2);
/// * janela de Baade (l 1.0°, b −3.9°) A_V ≈ 1.4–2.0 (E(B−V) ≈ 0.45–0.55, p.ex. Stanek 1996 e
///   Sumi 2004 — INCERTO na 2ª casa: depende da lei e de R_V, que no bojo é < 3.1);
/// * centro galáctico (b = 0) A_V ~25–35 (A_Ks ≈ 2.4–2.7, Fritz+2011/Nishiyama+2008 —
///   convertido com a lei de extinção, INCERTO em ±5 mag).
/// Formas: escala de altura ~100 pc no Sol (Misiriotis+2006 ~0.1 kpc; Marshall+2006 ~125 pc)
/// que encolhe para dentro e cresce para fora (flare: h = 60 pc em R = 4 kpc, 36 pc no centro;
/// o gás molecular do disco interno tem FWHM ~100–120 pc, Bronfman+1988 — a escala do flare é
/// ajuste, INCERTA); densidade no plano com escala radial de 3 kpc, de modo que a COLUNA
/// a(R)·h(R) cai com escala 1/(1/3000 − 1/8000) ≈ 4.8 kpc, maior que a das estrelas (a poeira
/// emissora do FIR do COBE dá ~5 kpc, Misiriotis+2006 — INCERTO, outros ajustes dão 3–5 kpc);
/// disco interno pobre em poeira dentro de ~3 kpc (buraco) exceto o disco nuclear / zona
/// molecular central (R ≲ 250 pc, amplitude ajustada para A_V(Sgr A*) ≈ 27–29); braços com
/// contraste moderado (o de 0.65 punha 2 mag a mais na janela de Baade, no braço de Sagitário).
/// Mais algumas nuvens escuras próximas e conhecidas ([`DUST_CLOUDS`]). DUST_AV_SUN = 1.1 mag/kpc é o
/// valor SUAVE (sem ruído); a mediana sobre linhas de visada no plano dá ~0.82 mag/kpc (a mediana
/// do fator log-normal é 1/DUST_NOISE_NORM ≈ 0.7, a média é 1).
pub const DUST_AV_SUN: f64 = 1.1e-3;
pub const DUST_RD: f64 = 3000.0;
pub const DUST_HZ: f64 = 100.0;
pub const DUST_R_FLARE: f64 = 8000.0;
pub const DUST_HOLE: f64 = 0.6;
pub const DUST_R_HOLE: f64 = 3000.0;
/// Disco nuclear (zona molecular central): A_V/pc no centro e raio gaussiano (pc).
pub const DUST_NUC_AV: f64 = 0.16;
pub const DUST_NUC_R: f64 = 250.0;
pub const DUST_ARM_AMP: f64 = 0.4;
/// Deslocamento de fase: a faixa de poeira fica na borda interna do braço.
pub const DUST_ARM_DPSI: f64 = 0.06;
/// Ondulação da fase dos braços da poeira (rad em ψ; o espaçamento entre braços é π/2) e
/// modulação do contraste ao longo do braço (fração): ver [`Model::dust_plane`].
pub const DUST_ARM_WOB: [f64; 2] = [0.12, 0.07];
pub const DUST_ARM_FRAG: f64 = 0.45;
pub const DUST_LOCAL_AMP: f64 = 0.5;
/// Ruído da poeira ([`dust_noise`]): fator log-normal exp(S·n)/DUST_NOISE_NORM, n ≈ N(0, 1) =
/// fBm de [`DUST_NOISE_OCT`] oitavas de ruído de gradiente+valor sobre hash inteiro (NÃO periódico:
/// cada célula tem gradiente e valor próprios), com rotação 3D irracional e deslocamento entre as
/// oitavas (as grades não se alinham), num domínio cisalhado em espiral (ver [`dust_noise`]).
/// 1/célula da 1ª oitava (pc⁻¹) no plano; em z as células são ZSTRETCH vezes mais finas.
pub const DUST_NOISE_SCALE: f64 = 1.0 / 300.0;
pub const DUST_NOISE_ZSTRETCH: f64 = 2.5;
pub const DUST_NOISE_OCT: usize = 3;
pub const DUST_NOISE_LACUN: f64 = 2.07;
pub const DUST_NOISE_GAIN: f64 = 0.55;
/// Peso do termo de valor por vértice (o gradiente puro zera nos vértices da grade, o que deixaria
/// a grade da 1ª oitava visível como um reticulado de pontos de poeira média).
pub const DUST_NOISE_VAL: f64 = 0.6;
/// Cisalhamento em espiral: o domínio do ruído gira de −WIND·ln(max(R, WIND_R)/R0) rad em torno do
/// eixo z (cisalhamento γ = WIND, independente de R). Uma bolha de ruído vira um filamento ~2.6×
/// mais longo que largo (γ = 1), enrolado no sentido dos braços mas mais aberto (pitch ~45° contra
/// 12.8°), como as "penas"/esporões de poeira que cruzam os braços das galáxias espirais. Com
/// γ = 2 (razão ~6) a galáxia toda parecia um redemoinho penteado. Dentro de WIND_R, rotação rígida.
pub const DUST_NOISE_WIND: f64 = 1.0;
pub const DUST_NOISE_WIND_R: f64 = 1500.0;
/// Rotação entre oitavas (ortonormal; quatérnio (0.81, 0.33, −0.41, 0.27) normalizado, 72.3°).
pub const DUST_NOISE_ROT: [f64; 9] = [
    0.5208747514910537, -0.7037773359840954, -0.4831013916500994,
    0.16580516898608355, 0.6385685884691849, -0.7514910536779325,
    0.8373757455268389, 0.3113320079522863, 0.4493041749502983,
];
/// Deslocamento entre oitavas (em células).
pub const DUST_NOISE_OFS: [f64; 3] = [37.21, -11.73, 23.57];
/// 1/rms da soma das oitavas (medido numericamente): deixa n com rms 1.
pub const DUST_NOISE_AMP: f64 = 2.755;
pub const DUST_NOISE_S: f64 = 0.85;
/// Média de exp(S·n) (medida numericamente; verificada por teste) — deixa o fator com média 1.
pub const DUST_NOISE_NORM: f64 = 1.430;

/// Nuvem escura próxima: elipsoide gaussiano visto do Sol na direção (l, b) graus a `d` pc, com o
/// eixo longo no plano do céu, inclinado `tilt` graus da direção de l crescente para b crescente;
/// σ (pc) ao longo do eixo longo, do eixo curto (no céu) e da linha de visada (profundidade; ≥ 15
/// pc para que o laço rápido, com passos de ~20 pc a 150 pc do Sol, não a perca), e A_V através do
/// centro.
#[derive(Clone, Copy, Debug)]
pub struct DustCloud {
    pub name: &'static str,
    pub l: f64,
    pub b: f64,
    pub d: f64,
    pub tilt: f64,
    pub sigma_long: f64,
    pub sigma_short: f64,
    pub sigma_depth: f64,
    pub av_center: f64,
}

pub const N_CLOUDS: usize = 4;
/// Nuvens escuras próximas que desenham as faixas escuras da Via Láctea a olho nu. Posições e
/// distâncias APROXIMADAS (ordens de grandeza de Dame+2001 em CO e das distâncias de Zucker+2019/
/// 2020); tamanhos e A_V ajustados ao olho, INCERTOS (A_V real varia muito dentro de cada uma;
/// aqui é a média através do centro, multiplicada pelo ruído da poeira). `av_center` é o A_V SEM
/// o ruído; o ruído local da realização atual o reduz em 2.5–4× nas três nuvens próximas (e o
/// aumenta ~1.3× no Cisne), então os valores foram escolhidos para que a mediana COM o ruído,
/// perto do centro, dê ~1.5 (`examples/diagnostics.rs`, seção model, "nuvens"). Se o ruído mudar,
/// refazer.
pub const DUST_CLOUDS: [DustCloud; N_CLOUDS] = [
    // Fenda de Áquila (parte sul da Grande Fenda): l ~20–40°, b ~0–+10°, ~200–250 pc
    DustCloud { name: "Fenda de Áquila", l: 30.0, b: 6.0, d: 230.0, tilt: 15.0, sigma_long: 35.0, sigma_short: 9.0, sigma_depth: 35.0, av_center: 3.8 },
    // Fenda do Cisne (parte norte da Grande Fenda): l ~65–85°, b ~−2–+5°, ~600–800 pc
    DustCloud { name: "Fenda do Cisne", l: 74.0, b: 2.0, d: 700.0, tilt: 0.0, sigma_long: 100.0, sigma_short: 22.0, sigma_depth: 100.0, av_center: 1.3 },
    // Ofiúco + Cachimbo: de (353°, +17°) a (2°, +4°), ~130–160 pc
    DustCloud { name: "Ofiúco/Cachimbo", l: 357.5, b: 10.5, d: 140.0, tilt: -55.0, sigma_long: 12.0, sigma_short: 4.5, sigma_depth: 15.0, av_center: 6.5 },
    // Saco de Carvão: l ~301°, b ~−1°, ~180 pc, ~5° de diâmetro
    DustCloud { name: "Saco de Carvão", l: 301.0, b: -1.0, d: 180.0, tilt: 0.0, sigma_long: 8.0, sigma_short: 6.0, sigma_depth: 15.0, av_center: 6.0 },
];

/// Nuvem em coordenadas de mundo (derivada de [`DustCloud`]; o GLSL traz os mesmos números):
/// A_V/pc = amp · exp(−(|Δ|² − t² − u²)·k_s − t²·k_l − u²·k_d), Δ = p − centro, t = Δ·eixo,
/// u = Δ·visada (direção Sol → centro).
#[derive(Clone, Copy, Debug)]
pub struct CloudW {
    pub center: DVec3,
    pub axis: DVec3,
    pub view: DVec3,
    pub k_long: f64,
    pub k_short: f64,
    pub k_depth: f64,
    pub amp: f64,
}

impl CloudW {
    fn new(c: &DustCloud) -> CloudW {
        let (l, b, t) = (c.l.to_radians(), c.b.to_radians(), c.tilt.to_radians());
        let dir = DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin());
        let e_l = DVec3::new(-l.sin(), l.cos(), 0.0);
        let e_b = DVec3::new(-b.sin() * l.cos(), -b.sin() * l.sin(), b.cos());
        CloudW {
            center: SUN_POS + dir * c.d,
            axis: (e_l * t.cos() + e_b * t.sin()).normalize(),
            view: dir,
            k_long: 0.5 / (c.sigma_long * c.sigma_long),
            k_short: 0.5 / (c.sigma_short * c.sigma_short),
            k_depth: 0.5 / (c.sigma_depth * c.sigma_depth),
            // A_V através do centro, vista do Sol: amp·√(2π)·σ_profundidade
            amp: c.av_center / ((2.0 * std::f64::consts::PI).sqrt() * c.sigma_depth),
        }
    }
}

#[inline(always)]
pub fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Normalizações derivadas (calculadas uma vez; o GLSL traz os mesmos números como literais).
#[derive(Clone, Copy, Debug)]
pub struct Model {
    /// Densidade no plano (z = 0) em R0, média azimutal, de cada população de disco.
    pub n_disk: [f64; N_DISK],
    /// Densidade central do bojo.
    pub n_bulge: f64,
    /// Densidade do halo × (r_q² + r_c²)^(3/2) (i.e. ρ = n_halo · m2^(−3/2)).
    pub n_halo: f64,
    /// A_V/pc da poeira no plano em R0 antes dos fatores de braço/ruído.
    pub dust_a0: f64,
    /// Nuvens escuras próximas em coordenadas de mundo.
    pub clouds: [CloudW; N_CLOUDS],
}

/// Termos dependentes de (x, y) comuns a estrelas e poeira.
#[derive(Clone, Copy, Debug)]
pub struct ArmTerms {
    /// cos²(2ψ) dos 4 braços principais.
    pub c2: f64,
    /// Envelope radial dos braços (0..1).
    pub env: f64,
    /// Crista gaussiana do Braço Local (0..1).
    pub local: f64,
}

#[inline]
pub fn arm_terms(x: f64, y: f64, r: f64, dpsi: f64) -> ArmTerms {
    let rr = r.max(1.0);
    let phi = y.atan2(x);
    let lnr = (rr / R0).ln();
    let psi = phi - lnr * ARM_INV_TAN_PITCH - ARM_PHI0 + dpsi;
    let c = (2.0 * psi).cos();
    let env = smoothstep(ARM_R_IN0, ARM_R_IN1, r) * (1.0 - smoothstep(ARM_R_OUT0, ARM_R_OUT1, r));
    // azimute relativo ao do Sol (φ = π), em (−π, π]
    let dphi = if phi > 0.0 { phi - std::f64::consts::PI } else { phi + std::f64::consts::PI };
    let delta = dphi - (rr / LOCAL_ARM_R).ln() * LOCAL_ARM_INV_TAN;
    let d = rr * delta * LOCAL_ARM_SIN / LOCAL_ARM_W;
    let a = (dphi - LOCAL_ARM_PHI_C) / LOCAL_ARM_PHI_SIG;
    let local = (-0.5 * (d * d + a * a)).exp();
    ArmTerms { c2: c * c, env, local }
}

impl Model {
    fn new() -> Model {
        let clouds = std::array::from_fn(|i| CloudW::new(&DUST_CLOUDS[i]));
        let mut m = Model { n_disk: [1.0; N_DISK], n_bulge: 1.0, n_halo: 1.0, dust_a0: 1.0, clouds };
        // Disco fino: densidade no plano ∝ coluna / (2 h); escala global para a densidade local.
        let mut thin = [0.0; 3];
        for p in 0..3 {
            thin[p] = THIN_COLUMN_W[p] / (2.0 * DISK_HZ[p]);
            m.n_disk[p] = thin[p];
        }
        let s = m.disk_surface(SUN_POS.x, SUN_POS.y);
        let z = SUN_POS.z.abs();
        let local_thin: f64 = (0..3).map(|p| s[p] * (-z / DISK_HZ[p]).exp()).sum();
        let scale = RHO_SUN * (1.0 - THICK_LOCAL_FRAC - HALO_LOCAL_FRAC) / local_thin;
        for p in 0..3 {
            m.n_disk[p] = thin[p] * scale;
        }
        m.n_disk[3] = RHO_SUN * THICK_LOCAL_FRAC / (s[3] * (-z / DISK_HZ[3]).exp());
        // Halo.
        m.n_halo = RHO_SUN * HALO_LOCAL_FRAC / m.halo(SUN_POS.x, SUN_POS.y, SUN_POS.z);
        // Bojo: ∫exp(−r_s²/2) dV = x0·y0·z0·J, J = 2π ∫ρ dρ ∫dc exp(−½·sqrt(ρ⁴ + c⁴)).
        let n = 1500;
        let h = 9.0 / n as f64;
        let mut j = 0.0;
        for i in 0..n {
            let rho = (i as f64 + 0.5) * h;
            let mut row = 0.0;
            for k in 0..n {
                let c = (k as f64 + 0.5) * h;
                row += (-0.5 * (rho.powi(4) + c.powi(4)).sqrt()).exp();
            }
            j += rho * row;
        }
        j *= 2.0 * std::f64::consts::TAU * h * h;
        m.n_bulge = BULGE_N_STARS / (BULGE_X0 * BULGE_Y0 * BULGE_Z0 * j);
        // Poeira: DUST_AV_SUN no plano, na posição do Sol, com ruído médio.
        m.dust_a0 = DUST_AV_SUN / m.dust_plane(SUN_POS.x, SUN_POS.y).0;
        m
    }

    /// Densidade no plano z = 0 das 4 populações de disco em (x, y).
    #[inline]
    pub fn disk_surface(&self, x: f64, y: f64) -> [f64; N_DISK] {
        let r2 = x * x + y * y;
        let r = r2.sqrt();
        let t = arm_terms(x, y, r, 0.0);
        let er = (-(r - R0) / THIN_RD).exp();
        let hole = (-r2 / (R_HOLE * R_HOLE)).exp();
        let c2 = t.c2;
        let shape = [c2 * c2 * c2, c2 * c2, c2];
        let mut out = [0.0; N_DISK];
        for p in 0..3 {
            let a = ARM_AMP[p] * t.env;
            let f = 1.0 - a + a * shape[p] * ARM_INV_MEAN[p] + LOCAL_ARM_AMP[p] * t.local;
            out[p] = self.n_disk[p] * er * (1.0 - THIN_HOLE[p] * hole) * f;
        }
        out[3] = self.n_disk[3] * (-(r - R0) / THICK_RD).exp();
        out
    }

    #[inline]
    pub fn bulge(&self, x: f64, y: f64, z: f64) -> f64 {
        let xb = x * BAR_COS + y * BAR_SIN;
        let yb = y * BAR_COS - x * BAR_SIN;
        let a = xb * (1.0 / BULGE_X0);
        let b = yb * (1.0 / BULGE_Y0);
        let c = z * (1.0 / BULGE_Z0);
        let s2 = a * a + b * b;
        let c2 = c * c;
        self.n_bulge * (-0.5 * (s2 * s2 + c2 * c2).sqrt()).exp()
    }

    #[inline]
    pub fn halo(&self, x: f64, y: f64, z: f64) -> f64 {
        let m2 = x * x + y * y + z * z * (1.0 / (HALO_Q * HALO_Q)) + HALO_RC * HALO_RC;
        self.n_halo / (m2 * m2.sqrt())
    }

    /// Densidade estelar (estrelas/pc³) de cada população.
    pub fn density(&self, p: DVec3) -> [f64; N_POP] {
        let s = self.disk_surface(p.x, p.y);
        let z = p.z.abs();
        [
            s[0] * (-z / DISK_HZ[0]).exp(),
            s[1] * (-z / DISK_HZ[1]).exp(),
            s[2] * (-z / DISK_HZ[2]).exp(),
            s[3] * (-z / DISK_HZ[3]).exp(),
            self.bulge(p.x, p.y, p.z),
            self.halo(p.x, p.y, p.z),
        ]
    }

    /// Poeira sem o ruído no plano z = 0 (A_V/pc) e a escala de altura local h(R) (pc): a poeira
    /// suave em (x, y, z) é `a · exp(−|z|/h)`.
    #[inline]
    pub fn dust_plane(&self, x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let r = r2.sqrt();
        // braços da poeira menos regulares que os das estrelas (só a poeira: a fase das estrelas é
        // intocável): pitch ondulado e contraste que varia ao longo de cada braço; harmônicos
        // inteiros em φ (contínuos na costura ±π), cada braço com um padrão diferente
        let phi = y.atan2(x);
        let lx = (r.max(1.0) * (1.0 / R0)).ln();
        let wob = DUST_ARM_WOB[0] * (3.0 * phi + 9.0 * lx + 0.7).sin() + DUST_ARM_WOB[1] * (7.0 * phi - 13.0 * lx + 2.1).sin();
        let frag = 1.0 + DUST_ARM_FRAG * (3.0 * phi - 11.0 * lx + 1.3).sin();
        let t = arm_terms(x, y, r, DUST_ARM_DPSI + wob);
        let a = DUST_ARM_AMP * t.env * frag;
        let c6 = t.c2 * t.c2 * t.c2;
        let arm = 1.0 - a + a * c6 * ARM_INV_MEAN[0] + DUST_LOCAL_AMP * t.local;
        let hole = 1.0 - DUST_HOLE * (-r2 / (DUST_R_HOLE * DUST_R_HOLE)).exp();
        let disk = self.dust_a0 * (-(r - R0) / DUST_RD).exp() * hole * arm;
        let nuc = DUST_NUC_AV * (-r2 / (DUST_NUC_R * DUST_NUC_R)).exp();
        (disk + nuc, DUST_HZ * ((r - R0) / DUST_R_FLARE).exp())
    }

    /// Nuvens escuras próximas (A_V/pc, sem o ruído) em `p`.
    #[inline]
    pub fn dust_clouds(&self, p: DVec3) -> f64 {
        let mut s = 0.0;
        for c in &self.clouds {
            let d = p - c.center;
            let (t, u) = (d.dot(c.axis), d.dot(c.view));
            let (t2, u2) = (t * t, u * u);
            s += c.amp * (-(d.length_squared() - t2 - u2) * c.k_short - t2 * c.k_long - u2 * c.k_depth).exp();
        }
        s
    }

    /// Poeira sem o ruído (A_V/pc): disco + nuvens.
    pub fn dust_smooth(&self, p: DVec3) -> f64 {
        let (a, h) = self.dust_plane(p.x, p.y);
        a * (-p.z.abs() / h).exp() + self.dust_clouds(p)
    }

    /// Extinção diferencial A_V em mag/pc.
    pub fn dust_av_per_pc(&self, p: DVec3) -> f64 {
        let s = self.dust_smooth(p);
        if s < 1e-12 {
            return s;
        }
        s * (DUST_NOISE_S * dust_noise(p)).exp() * (1.0 / DUST_NOISE_NORM)
    }
}

/// Hash inteiro de um vértice da grade do ruído (produtos por constantes ímpares + finalizador
/// "lowbias32"). Aritmética de u32 com estouro: o GLSL (`gm_noise_hash`) dá os mesmos bits.
#[inline(always)]
pub fn noise_hash(x: i32, y: i32, z: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

/// Uma oitava: ruído de gradiente (gradiente em [−1, 1]³ dos bits 0–29 do hash) + VAL × valor
/// (bits altos de hash·φ) por vértice, interpolação quíntica (C²). Média 0, contínuo, não periódico.
#[inline(always)]
pub fn grad_value_noise(q: DVec3) -> f64 {
    let fl = q.floor();
    let (ix, iy, iz) = (fl.x as i32, fl.y as i32, fl.z as i32);
    let f = q - fl;
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(f.x), fade(f.y), fade(f.z));
    let corner = |dx: i32, dy: i32, dz: i32| {
        let h = noise_hash(ix.wrapping_add(dx), iy.wrapping_add(dy), iz.wrapping_add(dz));
        let g = DVec3::new((h & 1023) as f64, ((h >> 10) & 1023) as f64, ((h >> 20) & 1023) as f64) * (2.0 / 1023.0) - DVec3::ONE;
        let val = (h.wrapping_mul(0x9e37_79b1) >> 8) as f64 * (2.0 / 16_777_215.0) - 1.0;
        DUST_NOISE_VAL * val + g.dot(f - DVec3::new(dx as f64, dy as f64, dz as f64))
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

/// Ruído determinístico da poeira, ~N(0, 1) (rms 1): fBm não periódico ([`grad_value_noise`]) no
/// domínio cisalhado em espiral (constantes `DUST_NOISE_*`).
pub fn dust_noise(p: DVec3) -> f64 {
    // cisalhamento: gira (x, y) de θ(R) = −WIND·ln(R/R0); uma estrutura fixa no domínio aparece no
    // azimute φ = φ_q + WIND·ln(R/R0), enrolada no mesmo sentido dos braços
    let r = (p.x * p.x + p.y * p.y).sqrt();
    let th = -DUST_NOISE_WIND * (r.max(DUST_NOISE_WIND_R) * (1.0 / R0)).ln();
    let (s, c) = th.sin_cos();
    let mut q = DVec3::new(c * p.x - s * p.y, s * p.x + c * p.y, p.z * DUST_NOISE_ZSTRETCH) * DUST_NOISE_SCALE;
    let m = &DUST_NOISE_ROT;
    let ofs = DVec3::from_array(DUST_NOISE_OFS);
    let mut n = 0.0;
    let mut amp = 1.0;
    for _ in 0..DUST_NOISE_OCT {
        n += amp * grad_value_noise(q);
        let r = DVec3::new(
            m[0] * q.x + m[1] * q.y + m[2] * q.z,
            m[3] * q.x + m[4] * q.y + m[5] * q.z,
            m[6] * q.x + m[7] * q.y + m[8] * q.z,
        );
        q = r * DUST_NOISE_LACUN + ofs;
        amp *= DUST_NOISE_GAIN;
    }
    n * DUST_NOISE_AMP
}

/// Modelo global (normalizações calculadas na primeira chamada).
pub fn model() -> &'static Model {
    static M: OnceLock<Model> = OnceLock::new();
    M.get_or_init(Model::new)
}

/// Densidade estelar (estrelas/pc³) de cada população em `pos`.
pub fn density(pos: DVec3) -> [f64; N_POP] {
    model().density(pos)
}

/// Extinção diferencial na banda V (mag/pc) em `pos`.
pub fn dust_av_per_pc(pos: DVec3) -> f64 {
    model().dust_av_per_pc(pos)
}

/// Extinção A_V (mag) acumulada no segmento `from`→`to` (integral numérica: Simpson composto com
/// passo ≤ ~16 pc, limitado a 2048 intervalos).
pub fn extinction_av(from: DVec3, to: DVec3) -> f64 {
    let m = model();
    let d = to - from;
    let len = d.length();
    if !(len > 0.0) {
        return 0.0;
    }
    let n = (((len / 16.0).ceil() as usize).clamp(8, 2048) + 1) & !1; // par
    let h = 1.0 / n as f64;
    let mut sum = m.dust_av_per_pc(from) + m.dust_av_per_pc(to);
    for i in 1..n {
        let w = if i & 1 == 1 { 4.0 } else { 2.0 };
        sum += w * m.dust_av_per_pc(from + d * (i as f64 * h));
    }
    sum * len * h / 3.0
}
