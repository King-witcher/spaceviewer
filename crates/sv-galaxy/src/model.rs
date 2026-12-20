//! Modelo analítico da Via Láctea: densidade estelar por população e poeira, em FORMA FECHADA.
//!
//! Tudo aqui é espelhado em `glsl/galaxy_model.glsl` (mesmas constantes, mesmas fórmulas, f32).
//! Um teste compara as constantes dos dois lados. Referencial de mundo: centro galáctico na
//! origem, disco no plano XY, Sol em [`sv_core::frame::SUN_POS`] (−X), rotação horária vista do
//! polo norte (+Z) — o Sol anda para +Y.
//!
//! Populações (índices `POP_*`):
//! * disco fino em 3 faixas de idade (jovem 0–0.15 Gyr, intermediário 0.15–2 Gyr, velho 2–10 Gyr)
//!   com escalas verticais crescentes e modulação pelos braços espirais observados (trechos de
//!   Reid et al. 2019, ver [ARMS]: 2 maiores + 2 menores + o esporão Local, irregulares;
//!   contraste forte nas jovens, ~10–20% nas velhas) e pela barra longa;
//! * disco espesso, bojo/barra triaxial (Dwek et al. 1995, modelo G2) e halo achatado r⁻³.

use std::sync::OnceLock;

use glam::DVec3;
use rayon::prelude::*;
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
/// Fração da densidade local (no Sol) do disco fino em cada faixa de idade (jovem, intermediária,
/// velha). Âncora da calibração das contagens locais: são os valores do modelo anterior (braços
/// regulares), que davam as contagens V < 6…9 certas; os braços novos não mexem na vizinhança.
pub const THIN_LOCAL_FRAC: [f64; 3] = [0.023_240, 0.276_112, 0.700_648];
/// Buraco central das populações jovens: fator `1 − h·exp(−(R/R_HOLE)²)`.
pub const THIN_HOLE: [f64; 3] = [0.92, 0.75, 0.0];
pub const R_HOLE: f64 = 3000.0;

/// Estrutura espiral observada da Via Láctea: trechos log-espirais de Reid et al. 2019 (ApJ 885,
/// 131, Tabela 2: ajuste às paralaxes de masers), estendidos além do trecho medido (que cobre
/// sobretudo o 1º e o 2º quadrantes) até a barra por dentro e até ~13–16 kpc por fora.
///
/// Azimute de Reid: β = π − φ (0 na direção do Sol, crescendo no sentido da rotação, horário visto
/// do polo norte). Cada braço: ln R(β) = ln R_k − t(β)·(β − β_k), t = tan ψ por trechos (o pitch
/// muda na "quina" β_k e nas extensões). Os dois braços MAIORES (Escudo–Centauro–OSC e Perseu)
/// nascem nas pontas da barra longa e aparecem em todas as idades; os MENORES (Sagitário–Carina e
/// Norma–Externo) e o esporão Local são sobretudo gás e estrelas jovens (Churchwell et al. 2009,
/// GLIMPSE; Benjamin 2008). Larguras: w(R) = 336 + 36·(R − 8.15 kpc) pc (Reid+2019) como σ da
/// gaussiana transversal das jovens; intermediárias √2·w, velhas 2·w.
///
/// Extensões (NÃO medidas; escolhidas para fechar a geometria):
/// * Escudo–Centauro continua com ψ = 14.1° para fora até β = −250° (R ≈ 16 kpc, o OSC);
/// * Perseu, por dentro de β = 115°, abre para 13° e termina na ponta distante da barra
///   (β ≈ 207°, R ≈ 5 kpc), como sugerem Reid+2019 (§ 4, "pode começar perto de (−3.5, −0.5) kpc");
/// * Sagitário–Carina, por dentro de β = 97°, 8.5° até a barra (≈ (−3, −3) kpc de Reid); por fora
///   (Carina, 4º quadrante) segue com 17.1° até β = −125°;
/// * Norma liga-se ao braço Externo com 9.5° (o ψ> do Externo é 9.4°: a ligação fecha sozinha em
///   R_k = 12.24 kpc após 347°), e o Externo segue com 3°.
/// O braço de 3 kpc e o "Connecting arm" (ligados à barra, não espirais) ficaram de fora.
#[derive(Clone, Copy, Debug)]
pub struct ArmDef {
    pub name: &'static str,
    /// Extensão em β (graus): ponta externa e interna, e as rampas (graus) em cada ponta.
    pub b_min: f64,
    pub b_max: f64,
    pub tau_out: f64,
    pub tau_in: f64,
    /// Quina: β_k (graus), R_k (kpc, com R0 = 8.15 de Reid; reescalado para o nosso R0), pitch
    /// (graus) para β < β_k e β > β_k.
    pub b_k: f64,
    pub r_k: f64,
    pub psi_lo: f64,
    pub psi_hi: f64,
    /// Extensões: novo pitch abaixo de b_lo2, abaixo de b_lo3 (< b_lo2) e acima de b_hi2.
    pub b_lo2: f64,
    pub psi_lo2: f64,
    pub b_lo3: f64,
    pub psi_lo3: f64,
    pub b_hi2: f64,
    pub psi_hi2: f64,
    /// Pesos do braço nas populações jovem, intermediária, velha e na poeira.
    pub w: [f64; 4],
    /// Fase das irregularidades (rad).
    pub ph: f64,
}

pub const N_ARMS: usize = 5;
/// Sem extensão: quina "nunca alcançada" e o mesmo pitch.
const NO: f64 = -1.0e4;
pub const ARMS: [ArmDef; N_ARMS] = [
    ArmDef { name: "Escudo-Centauro-OSC", b_min: -250.0, b_max: 110.0, tau_out: 60.0, tau_in: 15.0, b_k: 23.0, r_k: 4.91, psi_lo: 14.1, psi_hi: 12.1, b_lo2: NO, psi_lo2: 14.1, b_lo3: NO, psi_lo3: 14.1, b_hi2: -NO, psi_hi2: 12.1, w: [1.0, 1.0, 1.0, 1.0], ph: 0.0 },
    ArmDef { name: "Sagitário-Carina", b_min: -125.0, b_max: 230.0, tau_out: 50.0, tau_in: 15.0, b_k: 24.0, r_k: 6.04, psi_lo: 17.1, psi_hi: 1.0, b_lo2: NO, psi_lo2: 17.1, b_lo3: NO, psi_lo3: 17.1, b_hi2: 97.0, psi_hi2: 8.5, w: [1.0, 0.6, 0.25, 0.7], ph: 1.7 },
    ArmDef { name: "Perseu", b_min: -140.0, b_max: 215.0, tau_out: 50.0, tau_in: 15.0, b_k: 40.0, r_k: 8.87, psi_lo: 10.3, psi_hi: 8.7, b_lo2: NO, psi_lo2: 10.3, b_lo3: NO, psi_lo3: 10.3, b_hi2: 115.0, psi_hi2: 13.0, w: [1.0, 1.0, 1.0, 1.0], ph: 3.1 },
    ArmDef { name: "Norma-Externo", b_min: -410.0, b_max: 60.0, tau_out: 50.0, tau_in: 10.0, b_k: 18.0, r_k: 4.46, psi_lo: -1.0, psi_hi: 19.5, b_lo2: 5.0, psi_lo2: 9.5, b_lo3: -342.0, psi_lo3: 3.0, b_hi2: -NO, psi_hi2: 19.5, w: [0.8, 0.5, 0.25, 1.0], ph: 4.6 },
    ArmDef { name: "Local", b_min: -35.0, b_max: 55.0, tau_out: 25.0, tau_in: 25.0, b_k: 9.0, r_k: 8.26, psi_lo: 11.4, psi_hi: 11.4, b_lo2: NO, psi_lo2: 11.4, b_lo3: NO, psi_lo3: 11.4, b_hi2: -NO, psi_hi2: 11.4, w: [0.5, 0.2, 0.0, 0.3], ph: 5.9 },
];
/// Voltas avaliadas: (braço, deslocamento em β). Norma–Externo cobre 470° e tem duas voltas.
pub const N_WIND: usize = 6;
pub const WIND_ARM: [usize; N_WIND] = [0, 1, 2, 3, 3, 4];
pub const WIND_OFS: [f64; N_WIND] = [0.0, 0.0, 0.0, 0.0, -std::f64::consts::TAU, 0.0];
/// Contraste dos braços por população (jovem, intermediária, velha): fator de densidade
/// 1 + a·(S − S̄(R))/S̄(R), S = soma dos perfis dos braços, S̄(R) = sua média azimutal no anel (os
/// braços redistribuem as estrelas no azimute sem mudar o perfil radial do disco). Jovens: quase
/// tudo nos braços (interbraço ~8% da média); velhas: ±10–15% em torno da média do anel (p10 0.91,
/// p90 1.13 em 6–12 kpc; ver `examples/diagnostics.rs`, seção model).
pub const ARM_AMP: [f64; 3] = [0.92, 0.35, 0.10];
/// Piso de S̄ no denominador (onde quase não há braço, o fator fica ~1 em vez de explodir).
pub const ARM_FLOOR: [f64; 4] = [0.03, 0.03, 0.03, 0.03];
/// 1 = onde não há braços (S̄ < piso: o disco interno, antes das pontas da barra) a população fica
/// no nível interbraço 1 − a (jovens e intermediárias: pouca formação estelar ali); 0 = média 1
/// em todo anel (velhas: a luz do disco interno vai para a barra).
pub const ARM_DEPLETE: [f64; 3] = [1.0, 1.0, 0.0];
/// Tabela de S̄(R): ARM_MEAN_N anéis de ARM_MEAN_DR pc.
pub const ARM_MEAN_N: usize = 64;
/// Corte radial dos perfis dos braços (pc): 0 abaixo de [0], 1 acima de [1].
pub const ARM_R_CUT: [f64; 2] = [800.0, 1600.0];
pub const ARM_MEAN_DR: f64 = 400.0;
/// Irregularidades (funções determinísticas de β ao longo de cada braço, com a fase do braço):
/// ondulação da posição (em ln R), variação da largura, modulação da densidade, falhas (jovens)
/// e "penas" (feathers) que saem da borda externa com pitch ~40°.
pub const ARM_WOB: [f64; 2] = [0.035, 0.02];
pub const ARM_WIDTH_VAR: f64 = 0.25;
pub const ARM_MOD: [f64; 2] = [0.25, 0.15];
/// Penas: frequência em β (rad⁻¹; espaçamento ~1.2 kpc em R0), Δtan ψ em relação ao braço,
/// intensidade relativa ao pico do braço (jovens) e alcance (em σ).
pub const FEATHER_K: f64 = 40.0;
pub const FEATHER_DT: f64 = 0.6;
pub const FEATHER_AMP: f64 = 0.4;
pub const FEATHER_REACH: f64 = 1.5;
/// Faixa de poeira na borda INTERNA (côncava) do braço: centro a −DUST_LANE_OFS·σ, largura
/// DUST_LANE_W·σ (σ = largura das jovens).
pub const DUST_LANE_OFS: f64 = 0.7;
pub const DUST_LANE_W: f64 = 1.0;

/// Barra longa (Wegg, Gerhard & Portail 2015: semieixo ~5 kpc, fina): no disco intermediário e
/// velho, modulação m = 2 de média azimutal 1 (não muda a luz total) ao longo do eixo da barra
/// (o mesmo ângulo do bojo/barra, BAR_COS/BAR_SIN): 1 + B(R)·(cos¹⁶(φ − φ_b)/⟨cos¹⁶⟩ − 1),
/// B(R) = BAR_AMP·subida em R ∈ [1.0, 2.2] kpc·descida em [4.3, 5.4] kpc.
pub const LONG_BAR_AMP: [f64; 3] = [0.0, 0.4, 0.6];
pub const LONG_BAR_R: [f64; 4] = [1000.0, 2200.0, 4300.0, 5400.0];
/// 1/⟨cos¹⁶⟩ = 32768/6435.
pub const LONG_BAR_INV_MEAN: f64 = 32768.0 / 6435.0;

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
/// contraste moderado (faixas na borda interna dos braços estelares; mais forte punha mag a mais na
/// janela de Baade, que cruza o braço de Sagitário a ~1.2 kpc).
/// Mais algumas nuvens escuras próximas e conhecidas ([`DUST_CLOUDS`]). DUST_AV_SUN = 1.0 mag/kpc é o
/// valor SUAVE (sem ruído) MÉDIO no anel R = R0 (o Sol, num interbraço, tem ~0.93 disso); a
/// mediana sobre linhas de visada no plano dá ~0.78 mag/kpc (a mediana do fator log-normal é
/// 1/DUST_NOISE_NORM ≈ 0.7, a média é 1).
pub const DUST_AV_SUN: f64 = 1.0e-3;
pub const DUST_RD: f64 = 3000.0;
pub const DUST_HZ: f64 = 100.0;
pub const DUST_R_FLARE: f64 = 8000.0;
pub const DUST_HOLE: f64 = 0.6;
pub const DUST_R_HOLE: f64 = 3000.0;
/// Disco nuclear (zona molecular central): A_V/pc no centro e raio gaussiano (pc).
pub const DUST_NUC_AV: f64 = 0.16;
pub const DUST_NUC_R: f64 = 250.0;
/// Contraste dos braços na poeira (mesma forma 1 − a + a·S/S̄ das estrelas; S = faixas de poeira
/// na borda interna dos mesmos braços, ver [`DUST_LANE_OFS`]).
pub const DUST_ARM_AMP: f64 = 0.2;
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

/// Braço em unidades de trabalho (rad, ln pc), derivado de [`ArmDef`]; o GLSL traz os mesmos
/// números (`GM_ARM_*`).
#[derive(Clone, Copy, Debug)]
pub struct ArmW {
    pub b_min: f64,
    pub b_max: f64,
    pub tau_out: f64,
    pub tau_in: f64,
    pub b_k: f64,
    pub ln_rk: f64,
    pub t_lo: f64,
    pub t_hi: f64,
    pub b_lo2: f64,
    pub dt_lo2: f64,
    pub b_lo3: f64,
    pub dt_lo3: f64,
    pub b_hi2: f64,
    pub dt_hi2: f64,
    pub w: [f64; 4],
    pub ph: f64,
}

impl ArmW {
    fn new(a: &ArmDef) -> ArmW {
        let t = |deg: f64| deg.to_radians().tan();
        ArmW {
            b_min: a.b_min.to_radians(),
            b_max: a.b_max.to_radians(),
            tau_out: a.tau_out.to_radians(),
            tau_in: a.tau_in.to_radians(),
            b_k: a.b_k.to_radians(),
            ln_rk: (a.r_k * 1000.0 * R0 / 8150.0).ln(),
            t_lo: t(a.psi_lo),
            t_hi: t(a.psi_hi),
            b_lo2: a.b_lo2.to_radians(),
            dt_lo2: t(a.psi_lo2) - t(a.psi_lo),
            b_lo3: a.b_lo3.to_radians(),
            dt_lo3: t(a.psi_lo3) - t(a.psi_lo2),
            b_hi2: a.b_hi2.to_radians(),
            dt_hi2: t(a.psi_hi2) - t(a.psi_hi),
            w: a.w,
            ph: a.ph,
        }
    }
}

/// Normalizações derivadas (calculadas uma vez; o GLSL traz os mesmos números como literais).
#[derive(Clone, Copy, Debug)]
pub struct Model {
    /// Densidade no plano (z = 0) em R0, sem braços nem barra, de cada população de disco.
    pub n_disk: [f64; N_DISK],
    /// Densidade central do bojo.
    pub n_bulge: f64,
    /// Densidade do halo × (r_q² + r_c²)^(3/2) (i.e. ρ = n_halo · m2^(−3/2)).
    pub n_halo: f64,
    /// A_V/pc da poeira no plano em R0 antes dos fatores de braço/ruído.
    pub dust_a0: f64,
    /// Nuvens escuras próximas em coordenadas de mundo.
    pub clouds: [CloudW; N_CLOUDS],
    /// Braços em unidades de trabalho.
    pub arms: [ArmW; N_ARMS],
    /// S̄(R): média azimutal dos perfis dos braços [jovem, intermediária, velha, poeira] em anéis
    /// de raio i·ARM_MEAN_DR (interpolação linear): o fator dos braços tem média 1 em cada anel.
    pub arm_mean: [[f64; 4]; ARM_MEAN_N],
}

impl Model {
    fn new() -> Model {
        let clouds = std::array::from_fn(|i| CloudW::new(&DUST_CLOUDS[i]));
        let arms = std::array::from_fn(|i| ArmW::new(&ARMS[i]));
        let mut m = Model { n_disk: [1.0; N_DISK], n_bulge: 1.0, n_halo: 1.0, dust_a0: 1.0, clouds, arms, arm_mean: [[0.0; 4]; ARM_MEAN_N] };
        // S̄(R): média azimutal dos perfis em anéis (linhas em paralelo, cada uma determinística).
        let means: Vec<[f64; 4]> = (0..ARM_MEAN_N)
            .into_par_iter()
            .map(|i| {
                let r = i as f64 * ARM_MEAN_DR;
                let nphi = 4096;
                let mut acc = [0.0; 4];
                for j in 0..nphi {
                    let phi = (j as f64 + 0.5) / nphi as f64 * std::f64::consts::TAU;
                    let s = m.spiral(r * phi.cos(), r * phi.sin(), r);
                    for k in 0..4 {
                        acc[k] += s[k];
                    }
                }
                acc.map(|a| a / nphi as f64)
            })
            .collect();
        m.arm_mean.copy_from_slice(&means);
        // Disco fino: densidade local de cada faixa de idade fixada (THIN_LOCAL_FRAC).
        let s = m.disk_surface(SUN_POS.x, SUN_POS.y);
        let z = SUN_POS.z.abs();
        for p in 0..3 {
            m.n_disk[p] = RHO_SUN * (1.0 - THICK_LOCAL_FRAC - HALO_LOCAL_FRAC) * THIN_LOCAL_FRAC[p] / (s[p] * (-z / DISK_HZ[p]).exp());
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
        // Poeira: DUST_AV_SUN = média azimutal no plano em R0 (sem ruído; o fator dos braços tem
        // média 1 no anel). O Sol em si fica num interbraço, com menos poeira.
        m.dust_a0 = DUST_AV_SUN / (1.0 - DUST_HOLE * (-R0 * R0 / (DUST_R_HOLE * DUST_R_HOLE)).exp());
        m
    }

    /// Perfis somados dos braços em (x, y), sem normalizar: [jovem, intermediária, velha, poeira].
    /// Para cada volta de cada braço: posição ln R_braço(β) por trechos + ondulação; distância
    /// d ≈ R·(ln R − ln R_braço) (a correção cos ψ ≈ 0.98 foi omitida); gaussianas de σ = w(R),
    /// √2·w, 2·w (uma exp e dois quadrados); faixa de poeira deslocada para dentro; penas na borda
    /// externa; rampas nas pontas. Contínuo em toda parte (as voltas se recortam em pontos onde a
    /// rampa vale 0).
    #[inline]
    pub fn spiral(&self, x: f64, y: f64, r: f64) -> [f64; 4] {
        use std::f64::consts::{PI, TAU};
        let rr = r.max(1.0);
        let lnr = rr.ln();
        let beta0 = PI - y.atan2(x);
        let sig0 = (336.0 + 0.036 * (rr - 8150.0)).max(120.0);
        let mut s = [0.0; 4];
        for k in 0..N_WIND {
            let a = &self.arms[WIND_ARM[k]];
            let lo = a.b_max - TAU;
            let b = lo + (beta0 - lo).rem_euclid(TAU) + WIND_OFS[k];
            let taper = smoothstep(a.b_min, a.b_min + a.tau_out, b) * (1.0 - smoothstep(a.b_max - a.tau_in, a.b_max, b));
            let db = b - a.b_k;
            let ln_arm = a.ln_rk - a.t_lo * db.min(0.0) - a.t_hi * db.max(0.0) - a.dt_lo2 * (b - a.b_lo2).min(0.0) - a.dt_lo3 * (b - a.b_lo3).min(0.0) - a.dt_hi2 * (b - a.b_hi2).max(0.0)
                + ARM_WOB[0] * (2.3 * b + a.ph).sin()
                + ARM_WOB[1] * (5.9 * b + 1.7 * a.ph).sin();
            let u = lnr - ln_arm;
            let d = rr * u;
            let sig = sig0 * (1.0 + ARM_WIDTH_VAR * (3.7 * b + 2.3 * a.ph).sin());
            let x2 = d * d / (2.0 * sig * sig);
            let e_old = (-0.25 * x2).exp();
            let e_mid = e_old * e_old;
            let e_y = e_mid * e_mid;
            let amod = 1.0 + ARM_MOD[0] * (1.9 * b + 0.7 * a.ph).sin() + ARM_MOD[1] * (4.7 * b + 3.1 * a.ph).sin();
            let gap = smoothstep(-0.95, -0.5, (2.7 * b + 1.3 * a.ph).sin());
            let chi = FEATHER_K * (b + u / FEATHER_DT) + 1.5 * (13.0 * b + a.ph).sin();
            let c = 0.5 + 0.5 * chi.cos();
            let c2 = c * c;
            let c4 = c2 * c2;
            let fea = c4 * c4 * smoothstep(-0.3, 0.7, (0.21 * chi + 2.0 * a.ph).sin()) * smoothstep(0.4 * sig, sig, d) * (-d.max(0.0) / (FEATHER_REACH * sig)).exp();
            let tl = (d + DUST_LANE_OFS * sig) / (DUST_LANE_W * sig);
            let ed = (-0.5 * tl * tl).exp();
            s[0] += taper * amod * gap * a.w[0] * (e_y + FEATHER_AMP * fea);
            s[1] += taper * amod * (0.5 + 0.5 * gap) * a.w[1] * e_mid;
            s[2] += taper * a.w[2] * e_old;
            s[3] += taper * amod * a.w[3] * (ed + 0.6 * FEATHER_AMP * fea);
        }
        // d = R·(ln R − ln R_braço) encolhe para R → 0: sem o corte, todas as voltas se acenderiam
        // junto ao centro (os braços de verdade começam a ~3.4 kpc, nas pontas da barra).
        let cut = smoothstep(ARM_R_CUT[0], ARM_R_CUT[1], r);
        s.map(|v| v * cut)
    }

    /// S̄(R) interpolado (linear; constante além da tabela).
    #[inline]
    pub fn arm_mean_at(&self, r: f64) -> [f64; 4] {
        let u = (r * (1.0 / ARM_MEAN_DR)).min((ARM_MEAN_N - 1) as f64 - 1e-9);
        let i = u as usize;
        let f = u - i as f64;
        let (a, b) = (&self.arm_mean[i], &self.arm_mean[i + 1]);
        std::array::from_fn(|k| a[k] + (b[k] - a[k]) * f)
    }

    /// Densidade no plano z = 0 das 4 populações de disco em (x, y).
    #[inline]
    pub fn disk_surface(&self, x: f64, y: f64) -> [f64; N_DISK] {
        let r = (x * x + y * y).sqrt();
        self.disk_surface_arms(x, y, r, &self.spiral(x, y, r), &self.arm_mean_at(r))
    }

    /// [`Self::disk_surface`] com os braços já avaliados (`sp` = [`Self::spiral`], `sm` =
    /// [`Self::arm_mean_at`] em r): o laço da luz não resolvida avalia os braços uma vez por passo
    /// para estrelas e poeira.
    #[inline]
    pub fn disk_surface_arms(&self, x: f64, y: f64, r: f64, sp: &[f64; 4], sm: &[f64; 4]) -> [f64; N_DISK] {
        let r2 = x * x + y * y;
        let er = (-(r - R0) / THIN_RD).exp();
        let hole = (-r2 / (R_HOLE * R_HOLE)).exp();
        // barra longa: cos²(φ − φ_b) sem atan
        let cb = (x * BAR_COS + y * BAR_SIN) / r.max(1.0);
        let c2 = cb * cb;
        let c4 = c2 * c2;
        let c8 = c4 * c4;
        let bar = smoothstep(LONG_BAR_R[0], LONG_BAR_R[1], r) * (1.0 - smoothstep(LONG_BAR_R[2], LONG_BAR_R[3], r)) * (c8 * c8 * LONG_BAR_INV_MEAN - 1.0);
        let mut out = [0.0; N_DISK];
        for p in 0..3 {
            let den = sm[p].max(ARM_FLOOR[p]);
            let dep = ARM_DEPLETE[p] + (1.0 - ARM_DEPLETE[p]) * sm[p] / den;
            let f = 1.0 - ARM_AMP[p] * dep + ARM_AMP[p] * sp[p] / den;
            out[p] = self.n_disk[p] * er * (1.0 - THIN_HOLE[p] * hole) * f * (1.0 + LONG_BAR_AMP[p] * bar);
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
        self.dust_plane_arms(r2, r, self.spiral(x, y, r)[3], self.arm_mean_at(r)[3])
    }

    /// [`Self::dust_plane`] com os braços já avaliados (`sd`, `sm` = componente de poeira de
    /// [`Self::spiral`] e de [`Self::arm_mean_at`] em r).
    #[inline]
    pub fn dust_plane_arms(&self, r2: f64, r: f64, sd: f64, sm: f64) -> (f64, f64) {
        // faixas de poeira na borda interna dos mesmos braços das estrelas
        let arm = 1.0 + DUST_ARM_AMP * (sd - sm) / sm.max(ARM_FLOOR[3]);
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
