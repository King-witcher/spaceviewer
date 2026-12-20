//! Síntese de populações estelares: IMF + história de formação estelar + evolução estelar
//! aproximada → tabelas por (população, banda de luminosidade) usadas na geração dos nós.
//!
//! A amostragem é ESTRATIFICADA em log-massa e, para cada massa, em cada fase evolutiva
//! (sequência principal, subgigante, RGB, queima de He/clump, AGB, anã branca; supergigantes para
//! as massivas). Cada amostra carrega o peso `IMF(estrato de massa) × P_SFH(janela de idade)`, de
//! modo que fases raríssimas e muito luminosas (topo do RGB/AGB, supergigantes) recebem tantas
//! amostras quanto as comuns. Antes de separar por banda aplica-se a dispersão física
//! (metalicidade etc.), de modo que as tabelas formam uma nuvem contínua no diagrama HR.

use rayon::prelude::*;
use sv_core::octree::{band_level, MAX_LEVEL};
use sv_core::photometry::lum_v_from_abs_mag;
use sv_core::stellar::{bolometric_correction_v as bc_flower, M_BOL_SUN, TEFF_SUN};
use sv_core::StarKind;

use crate::model::{smoothstep, N_POP};
use crate::rng::Rng;

/// Número de níveis/bandas (0..=MAX_LEVEL).
pub const NL: usize = MAX_LEVEL as usize + 1;

/// IMF: lei de potência quebrada tipo Kroupa, ξ(m) ∝ m^(−α). O trecho 0.08–0.5 é o de Kroupa
/// (2001); acima de 0.5 M☉ os expoentes foram ajustados à função de massa ATUAL da vizinhança
/// solar (censo RECONS/10 pc e Reid+2002: ~plana em log m até ~1 M☉, íngreme acima), que é o que
/// o céu mostra. Ver relatório do crate.
pub const IMF_BREAKS: [f64; 4] = [0.08, 0.5, 1.0, 120.0];
pub const IMF_ALPHA: [f64; 3] = [1.25, 1.4, 3.0];

/// Grade da tabela "luminosidade média por estrela das estrelas mais fracas que M_V".
pub const FAINT_LUM_MV_MIN: f64 = -12.0;
pub const FAINT_LUM_MV_STEP: f64 = 0.125;
pub const FAINT_LUM_N: usize = 297; // até M_V = +25
/// Número de nós de temperatura da luz fraca acumulada: os mesmos 256 nós da LUT de cor de
/// `sv_core::color::build_color_lut` (nó t ↔ código de temperatura t·257, log-espaçados de
/// `TEFF_CODE_MIN_K` a `TEFF_CODE_MAX_K`).
pub const FAINT_TEFF_N: usize = 256;

/// Definição de uma população: história de formação estelar e desvios de metalicidade.
#[derive(Clone, Copy, Debug)]
pub struct PopDef {
    /// Nós (idade em Gyr, taxa relativa de formação), interpolação linear; zero fora.
    pub sfh: &'static [(f64, f64)],
    /// Desvio em log Teff da sequência principal (anãs pobres em metais são mais quentes).
    pub dlogt_ms: f64,
    /// Desvio em log Teff do ramo das gigantes.
    pub dlogt_giant: f64,
    /// Extensão azul do ramo horizontal (0 = só clump vermelho).
    pub hb_blue: f64,
}

pub const POP_DEFS: [PopDef; N_POP] = [
    PopDef { sfh: &[(0.0, 1.0), (0.15, 1.0)], dlogt_ms: 0.0, dlogt_giant: 0.0, hb_blue: 0.0 },
    PopDef { sfh: &[(0.15, 1.0), (2.0, 1.0)], dlogt_ms: 0.0, dlogt_giant: 0.0, hb_blue: 0.0 },
    PopDef { sfh: &[(2.0, 1.0), (10.0, 1.0)], dlogt_ms: 0.0, dlogt_giant: 0.0, hb_blue: 0.0 },
    PopDef { sfh: &[(9.5, 0.0), (10.0, 1.0), (12.0, 1.0), (12.5, 0.0)], dlogt_ms: 0.010, dlogt_giant: 0.018, hb_blue: 0.0 },
    PopDef { sfh: &[(6.0, 0.0), (9.0, 1.0), (11.0, 1.0), (12.5, 0.0)], dlogt_ms: 0.0, dlogt_giant: -0.004, hb_blue: 0.0 },
    PopDef { sfh: &[(10.5, 0.0), (11.5, 1.0), (13.0, 1.0), (13.3, 0.0)], dlogt_ms: 0.030, dlogt_giant: 0.045, hb_blue: 1.0 },
];

// ---------------------------------------------------------------------------------------------
// Tabelas empíricas
// ---------------------------------------------------------------------------------------------

/// Sequência principal "média de campo" (Pecaut & Mamajek 2013, versão estendida):
/// (massa M☉, Teff K, log L/L☉, M_V). M_V = NaN → calculado de L e da BC de Flower (sv-core).
/// Para Teff ≤ 4050 K usa-se o M_V empírico: o polinômio de Flower diverge para anãs M.
const MS_TAB: &[(f64, f64, f64, f64)] = &[
    (0.079, 2380.0, -3.52, 19.36),
    (0.085, 2570.0, -3.28, 18.84),
    (0.090, 2680.0, -3.21, 17.81),
    (0.093, 2740.0, -3.09, 17.07),
    (0.102, 2810.0, -3.02, 16.62),
    (0.123, 2930.0, -2.79, 15.51),
    (0.162, 3060.0, -2.52, 14.30),
    (0.184, 3110.0, -2.37, 13.57),
    (0.23, 3210.0, -2.20, 12.80),
    (0.28, 3270.0, -2.02, 12.19),
    (0.37, 3430.0, -1.79, 11.14),
    (0.44, 3560.0, -1.54, 10.30),
    (0.50, 3660.0, -1.39, 9.69),
    (0.57, 3850.0, -1.16, 8.91),
    (0.63, 4050.0, -1.00, 8.15),
    (0.68, 4440.0, -0.76, f64::NAN),
    (0.72, 4600.0, -0.66, f64::NAN),
    (0.75, 4830.0, -0.56, f64::NAN),
    (0.78, 5040.0, -0.47, f64::NAN),
    (0.82, 5170.0, -0.40, f64::NAN),
    (0.87, 5270.0, -0.33, f64::NAN),
    (0.93, 5480.0, -0.19, f64::NAN),
    (0.98, 5660.0, -0.05, f64::NAN),
    (1.02, 5770.0, 0.01, f64::NAN),
    (1.08, 5930.0, 0.13, f64::NAN),
    (1.21, 6280.0, 0.36, f64::NAN),
    (1.33, 6550.0, 0.51, f64::NAN),
    (1.46, 6810.0, 0.69, f64::NAN),
    (1.61, 7220.0, 0.86, f64::NAN),
    (1.76, 7650.0, 1.00, f64::NAN),
    (1.88, 8080.0, 1.12, f64::NAN),
    (2.05, 8840.0, 1.36, f64::NAN),
    (2.30, 9700.0, 1.58, f64::NAN),
    (2.75, 10700.0, 1.92, f64::NAN),
    (3.38, 12500.0, 2.28, f64::NAN),
    (3.90, 14000.0, 2.55, f64::NAN),
    (4.70, 15700.0, 2.87, f64::NAN),
    (5.40, 17000.0, 3.08, f64::NAN),
    (7.30, 20600.0, 3.47, f64::NAN),
    (11.8, 26000.0, 4.13, f64::NAN),
    (17.7, 31400.0, 4.65, f64::NAN),
    (20.2, 33300.0, 4.82, f64::NAN),
    (23.6, 35100.0, 4.99, f64::NAN),
    (28.0, 37100.0, 5.18, f64::NAN),
    (35.0, 39500.0, 5.36, f64::NAN),
    (43.0, 41400.0, 5.54, f64::NAN),
    (50.0, 42900.0, 5.67, f64::NAN),
    (59.0, 44900.0, 5.82, f64::NAN),
    (85.0, 47000.0, 6.05, f64::NAN),
    (120.0, 49000.0, 6.25, f64::NAN),
];

/// Vida na sequência principal (massa, Gyr) acima de 1 M☉; abaixo vale 10 Gyr·m^−2.5.
const TMS_TAB: &[(f64, f64)] = &[
    (1.0, 10.0),
    (1.25, 4.9),
    (1.5, 2.8),
    (2.0, 1.15),
    (3.0, 0.37),
    (5.0, 0.10),
    (7.0, 0.046),
    (10.0, 0.024),
    (15.0, 0.0125),
    (20.0, 0.0088),
    (30.0, 0.0060),
    (40.0, 0.0048),
    (60.0, 0.0038),
    (120.0, 0.0028),
];

/// Duração da fase de subgigante e do RGB como fração da vida na SP (massa, fração).
const FSG_TAB: &[(f64, f64)] = &[(0.8, 0.15), (1.0, 0.15), (1.5, 0.05), (2.0, 0.015), (3.0, 0.008), (8.0, 0.005)];
const FRGB_TAB: &[(f64, f64)] = &[(0.8, 0.07), (1.0, 0.07), (1.5, 0.08), (2.0, 0.04), (2.5, 0.02), (5.0, 0.012), (8.0, 0.010)];

/// Ramo das gigantes de 1 M☉, metalicidade solar: (log L, log Teff).
const GB_TAB: &[(f64, f64)] = &[
    (-0.5, 3.722),
    (0.0, 3.715),
    (0.6, 3.700),
    (1.0, 3.685),
    (1.7, 3.650),
    (2.0, 3.630),
    (2.5, 3.597),
    (3.0, 3.562),
    (3.4, 3.512),
    (3.7, 3.482),
    (4.2, 3.458),
    (5.0, 3.440),
];

/// BC_V de anãs brancas frias (quase corpo negro; a BC de Flower só vale para estrelas normais).
const WD_BC_COOL: &[(f64, f64)] = &[(3000.0, -1.8), (4000.0, -0.80), (5000.0, -0.30), (6000.0, -0.05)];

fn interp(tab: &[(f64, f64)], x: f64) -> f64 {
    if x <= tab[0].0 {
        return tab[0].1;
    }
    for w in tab.windows(2) {
        if x <= w[1].0 {
            let t = (x - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + (w[1].1 - w[0].1) * t;
        }
    }
    tab[tab.len() - 1].1
}

/// Interpolação log-log.
fn interp_loglog(tab: &[(f64, f64)], x: f64) -> f64 {
    if x <= tab[0].0 {
        return tab[0].1;
    }
    for w in tab.windows(2) {
        if x <= w[1].0 {
            let t = (x / w[0].0).ln() / (w[1].0 / w[0].0).ln();
            return w[0].1 * (w[1].1 / w[0].1).powf(t);
        }
    }
    tab[tab.len() - 1].1
}

/// Vida na sequência principal (Gyr).
pub fn t_ms_gyr(m: f64) -> f64 {
    if m <= 1.0 { 10.0 * m.powf(-2.5) } else { interp_loglog(TMS_TAB, m) }
}

/// (log Teff, log L, M_V) da sequência principal média para a massa `m`.
fn ms_lookup(m: f64) -> (f64, f64, f64) {
    let lm = m.log10();
    let row = |r: &(f64, f64, f64, f64)| {
        let mv = if r.3.is_nan() { M_BOL_SUN - 2.5 * r.2 - bc_flower(r.1) } else { r.3 };
        (r.1.log10(), r.2, mv)
    };
    if m <= MS_TAB[0].0 {
        return row(&MS_TAB[0]);
    }
    for w in MS_TAB.windows(2) {
        if m <= w[1].0 {
            let t = (lm - w[0].0.log10()) / (w[1].0.log10() - w[0].0.log10());
            let (a, b) = (row(&w[0]), row(&w[1]));
            return (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t);
        }
    }
    row(&MS_TAB[MS_TAB.len() - 1])
}

fn giant_logt(logl: f64, m: f64, def: &PopDef) -> f64 {
    (interp(GB_TAB, logl) + 0.12 * m.log10() + def.dlogt_giant).max(3.462)
}

fn bc_wd(teff: f64) -> f64 {
    if teff >= 6000.0 { bc_flower(teff.min(50000.0)).max(-4.3) } else { interp(WD_BC_COOL, teff) }
}

fn mv_from(logl: f64, logt: f64) -> f64 {
    M_BOL_SUN - 2.5 * logl - bc_flower(10f64.powf(logt))
}

// ---------------------------------------------------------------------------------------------
// IMF e SFH
// ---------------------------------------------------------------------------------------------

struct Imf {
    k: [f64; 3],
    total: f64,
}

impl Imf {
    fn new() -> Imf {
        let mut k = [1.0; 3];
        for i in 1..3 {
            k[i] = k[i - 1] * IMF_BREAKS[i].powf(IMF_ALPHA[i] - IMF_ALPHA[i - 1]);
        }
        let mut imf = Imf { k, total: 1.0 };
        imf.total = imf.number(IMF_BREAKS[0], IMF_BREAKS[3]);
        imf
    }
    /// Fração (em número) das estrelas com massa em [a, b].
    fn number(&self, a: f64, b: f64) -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            let lo = a.max(IMF_BREAKS[i]);
            let hi = b.min(IMF_BREAKS[i + 1]);
            if hi > lo {
                let e = 1.0 - IMF_ALPHA[i];
                s += self.k[i] * (hi.powf(e) - lo.powf(e)) / e;
            }
        }
        s / self.total
    }
}

struct Sfh {
    a: Vec<f64>,
    r: Vec<f64>,
    c: Vec<f64>,
}

impl Sfh {
    fn new(nodes: &[(f64, f64)]) -> Sfh {
        let a: Vec<f64> = nodes.iter().map(|n| n.0).collect();
        let r: Vec<f64> = nodes.iter().map(|n| n.1).collect();
        let mut c = vec![0.0; a.len()];
        for i in 1..a.len() {
            c[i] = c[i - 1] + 0.5 * (r[i] + r[i - 1]) * (a[i] - a[i - 1]);
        }
        let tot = c[c.len() - 1];
        let r = r.iter().map(|x| x / tot).collect();
        let c = c.iter().map(|x| x / tot).collect();
        Sfh { a, r, c }
    }
    fn min(&self) -> f64 {
        self.a[0]
    }
    fn max(&self) -> f64 {
        self.a[self.a.len() - 1]
    }
    /// Fração das estrelas formadas com idade ≤ `age`.
    fn cdf(&self, age: f64) -> f64 {
        if age <= self.a[0] {
            return 0.0;
        }
        for i in 1..self.a.len() {
            if age <= self.a[i] {
                let d = age - self.a[i - 1];
                let slope = (self.r[i] - self.r[i - 1]) / (self.a[i] - self.a[i - 1]);
                return self.c[i - 1] + d * (self.r[i - 1] + 0.5 * slope * d);
            }
        }
        1.0
    }
}

// ---------------------------------------------------------------------------------------------
// Evolução estelar aproximada
// ---------------------------------------------------------------------------------------------

/// Estado de uma estrela: (log L_bol, log Teff, M_V, tipo, massa atual).
#[derive(Clone, Copy, Debug)]
pub struct State {
    pub logl: f64,
    pub logt: f64,
    pub mv: f64,
    pub kind: StarKind,
    pub mass: f64,
}

/// Trilha evolutiva pré-calculada de uma massa inicial numa população.
pub struct Track {
    pub m: f64,
    def: PopDef,
    /// Durações (Gyr): SP, subgigante, RGB, queima de He, AGB (ou pós-SP total para massivas).
    pub t_ms: f64,
    pub t_sg: f64,
    pub t_rgb: f64,
    pub t_he: f64,
    pub t_agb: f64,
    logt_tab: f64,
    logl_tab: f64,
    mv_tab: f64,
    tau_ref: f64,
    a_t: f64,
    logl_tams: f64,
    logt_tams: f64,
    logl_base: f64,
    logl_tip: f64,
    logl_he: f64,
    logl_agb_tip: f64,
}

/// Brilho ao longo da SP: fator ~2.1 (0.33 dex) do início ao fim.
const MS_BRIGHTENING_DEX: f64 = 0.33;
/// dt/dlnL ∝ L^(−γ) na subida do RGB/AGB (crescimento do núcleo de He).
const GIANT_GAMMA: f64 = 0.86;
/// Massa inicial acima da qual a estrela termina em supernova (sem anã branca).
pub const M_SN: f64 = 8.0;

impl Track {
    pub fn new(m: f64, def: &PopDef) -> Track {
        let t_ms = t_ms_gyr(m);
        let (logt_tab, logl_tab, mv_tab) = ms_lookup(m);
        let tau_ref = (5.0 / t_ms).min(0.45);
        let a_t = 0.10 * smoothstep(1.05, 1.7, m) + 0.07 * smoothstep(10.0, 40.0, m);
        let logl_tams = logl_tab + MS_BRIGHTENING_DEX * (1.0 - tau_ref);
        let logt_tams = logt_tab + def.dlogt_ms - a_t * (1.0 - tau_ref * tau_ref);
        let massive = m >= M_SN;
        let (t_sg, t_rgb, t_he, t_agb);
        let logl_he = if m <= 1.8 {
            1.68
        } else if m <= 2.2 {
            1.68 + (1.55 - 1.68) * (m - 1.8) / 0.4
        } else {
            1.55 + 3.9 * (m / 2.2).log10()
        };
        if massive {
            t_sg = 0.0;
            t_rgb = 0.0;
            t_he = 0.11 * t_ms;
            t_agb = 0.0;
        } else {
            t_sg = interp_loglog(FSG_TAB, m) * t_ms;
            t_rgb = interp_loglog(FRGB_TAB, m) * t_ms;
            let he_hi = 0.22 * t_ms_gyr(m.max(2.2));
            t_he = if m <= 1.6 {
                0.10
            } else if m <= 2.2 {
                0.10 * (he_hi / 0.10).powf((m / 1.6).ln() / (2.2f64 / 1.6).ln())
            } else {
                he_hi
            };
            t_agb = 0.12 * t_he;
        }
        // Subgigante: leve subida de L nas de baixa massa, leve queda ao cruzar o "gap" nas outras.
        let dl_sg = 0.12 + (-0.10 - 0.12) * smoothstep(1.3, 2.2, m);
        let logl_base = logl_tams + dl_sg;
        let tip_lo = 3.40;
        let tip_hi = logl_he + 0.25;
        let logl_tip = (tip_lo + (tip_hi - tip_lo) * smoothstep(1.8, 2.2, m)).max(logl_base + 0.1);
        let logl_agb_tip = (3.6 + 1.2 * m.log10()).max(logl_he + 0.4);
        Track {
            m,
            def: *def,
            t_ms,
            t_sg,
            t_rgb,
            t_he,
            t_agb,
            logt_tab,
            logl_tab,
            mv_tab,
            tau_ref,
            a_t,
            logl_tams,
            logt_tams,
            logl_base,
            logl_tip,
            logl_he,
            logl_agb_tip,
        }
    }

    pub fn massive(&self) -> bool {
        self.m >= M_SN
    }

    /// Idade (Gyr) em que a estrela vira remanescente.
    pub fn t_end(&self) -> f64 {
        self.t_ms + self.t_sg + self.t_rgb + self.t_he + self.t_agb
    }

    fn giant_kind(&self) -> StarKind {
        if self.m >= 6.5 { StarKind::Supergiant } else { StarKind::Giant }
    }

    /// Sequência principal; `tau` = idade / t_ms ∈ [0, 1].
    pub fn ms(&self, tau: f64) -> State {
        let dl = MS_BRIGHTENING_DEX * (tau - self.tau_ref);
        let logt_ref = self.logt_tab;
        let logt_now = logt_ref - self.a_t * (tau * tau - self.tau_ref * self.tau_ref);
        let mut mv = self.mv_tab - 2.5 * dl;
        if self.a_t > 0.0 {
            mv -= bc_flower(10f64.powf(logt_now)) - bc_flower(10f64.powf(logt_ref));
        }
        State { logl: self.logl_tab + dl, logt: logt_now + self.def.dlogt_ms, mv, kind: StarKind::MainSequence, mass: self.m }
    }

    /// Subgigante / travessia do gap de Hertzsprung; `s` ∈ [0, 1] linear no tempo.
    pub fn sgb(&self, s: f64) -> State {
        let logl = self.logl_tams + (self.logl_base - self.logl_tams) * s;
        let t_end = giant_logt(self.logl_base, self.m, &self.def).min(self.logt_tams);
        let logt = self.logt_tams + (t_end - self.logt_tams) * s;
        State { logl, logt, mv: mv_from(logl, logt), kind: StarKind::Subgiant, mass: self.m }
    }

    /// Ramo das gigantes vermelhas; `s` ∈ [0, 1] uniforme em ln L.
    pub fn rgb(&self, s: f64) -> State {
        let logl = self.logl_base + (self.logl_tip - self.logl_base) * s;
        let logt = giant_logt(logl, self.m, &self.def);
        State { logl, logt, mv: mv_from(logl, logt), kind: self.giant_kind(), mass: self.m }
    }

    /// Fator γ·Δln L do mapa tempo↔s do RGB (ver [`TimeMap::Exp`]).
    fn rgb_gd(&self) -> f64 {
        let g = GIANT_GAMMA * (1.0 - 0.6 * smoothstep(1.8, 2.4, self.m));
        g * (self.logl_tip - self.logl_base) * std::f64::consts::LN_10
    }

    /// Queima central de He: clump vermelho (baixa massa), ramo horizontal azul (halo) ou laços
    /// azuis (massa intermediária). `s` linear no tempo, `r` ∈ [0,1) variável auxiliar por estrela.
    pub fn cheb(&self, s: f64, r: f64) -> State {
        let logl = self.logl_he + 0.10 * s;
        let red = giant_logt(logl, self.m, &self.def) + 0.025;
        let loop_amp = 0.20 * smoothstep(3.0, 6.0, self.m) + 0.15 * smoothstep(6.0, 8.0, self.m);
        let sn = (std::f64::consts::PI * s).sin();
        let mut logt = red + loop_amp * sn * sn;
        if self.def.hb_blue > 0.0 && self.m < 1.5 {
            // ramo horizontal: do vermelho até ~9500 K conforme a massa perdida (variável r)
            logt += (3.98 - logt) * self.def.hb_blue * r * r;
        }
        State { logl, logt, mv: mv_from(logl, logt), kind: self.giant_kind(), mass: self.m }
    }

    /// Ramo assintótico; `s` uniforme em ln L.
    pub fn agb(&self, s: f64) -> State {
        let l0 = self.logl_he + 0.15;
        let logl = l0 + (self.logl_agb_tip - l0) * s;
        let logt = (giant_logt(logl, self.m, &self.def) + 0.008).max(3.462);
        State { logl, logt, mv: mv_from(logl, logt), kind: self.giant_kind(), mass: self.m }
    }

    fn agb_gd(&self) -> f64 {
        GIANT_GAMMA * (self.logl_agb_tip - self.logl_he - 0.15) * std::f64::consts::LN_10
    }

    /// Pós-SP de estrelas massivas: supergigante azul/amarela (travessia) e vermelha, ou
    /// LBV/Wolf–Rayet nas mais massivas. `s` linear no tempo.
    pub fn massive_post(&self, s: f64, r: f64) -> State {
        let logl = self.logl_tams + 0.15 + 0.10 * s;
        let logt_rsg = (3.585 - 0.04 * (logl - 4.5)).clamp(3.53, 3.62) + 0.035 * (2.0 * r - 1.0);
        let f_red = 0.70 * (1.0 - smoothstep(20.0, 40.0, self.m));
        let floor = logt_rsg + (4.0 - logt_rsg) * smoothstep(25.0, 40.0, self.m);
        let s_x = 1.0 - f_red;
        let logt = if s >= s_x {
            logt_rsg
        } else {
            let u = s / s_x;
            if f_red > 0.0 {
                self.logt_tams + (floor - self.logt_tams) * u
            } else if u < 0.6 {
                self.logt_tams + (floor - self.logt_tams) * (u / 0.6)
            } else {
                floor + (4.65 - floor) * ((u - 0.6) / 0.4)
            }
        };
        State { logl, logt, mv: mv_from(logl, logt), kind: StarKind::Supergiant, mass: self.m }
    }

    /// Anã branca com `t_cool` Gyr de resfriamento (lei de Mestel).
    pub fn wd(&self, t_cool: f64) -> State {
        let m_wd = (0.109 * self.m + 0.394).min(1.35);
        let tau = 6.1e-3 * (m_wd / 0.6).powf(5.0 / 7.0); // Gyr
        let logl = (-1.4 * ((t_cool + 1.0e-4) / tau).log10()).min(2.5);
        let chandra = |x: f64| (1.0 - (x / 1.44).powf(4.0 / 3.0)).sqrt();
        let radius = 0.0127 * (m_wd / 0.6).powf(-1.0 / 3.0) * chandra(m_wd) / chandra(0.6);
        let teff = (TEFF_SUN * (10f64.powf(logl) / (radius * radius)).powf(0.25)).min(120_000.0);
        let mv = M_BOL_SUN - 2.5 * logl - bc_wd(teff);
        State { logl, logt: teff.log10(), mv, kind: StarKind::WhiteDwarf, mass: m_wd }
    }
}

/// Mapa entre a coordenada de fase `s` ∈ [0,1] e a fração de tempo decorrida da fase.
#[derive(Clone, Copy)]
enum TimeMap {
    /// tempo = s
    Linear,
    /// s uniforme em ln L com dt/dlnL ∝ L^(−γ): T(s) = (1 − e^(−gd·s)) / (1 − e^(−gd))
    Exp(f64),
    /// s uniforme em ln(t + ta): T(s)·Δ = ta·(ρ^s − 1), ρ = (Δ + ta)/ta
    Log { ta: f64, delta: f64 },
}

impl TimeMap {
    fn t(&self, s: f64) -> f64 {
        match *self {
            TimeMap::Linear => s,
            TimeMap::Exp(gd) => {
                if gd.abs() < 1e-9 {
                    s
                } else {
                    (-gd * s).exp_m1() / (-gd).exp_m1()
                }
            }
            TimeMap::Log { ta, delta } => ta * (((delta + ta) / ta).powf(s) - 1.0) / delta,
        }
    }
    fn s(&self, t: f64) -> f64 {
        match *self {
            TimeMap::Linear => t,
            TimeMap::Exp(gd) => {
                if gd.abs() < 1e-9 {
                    t
                } else {
                    -(t * (-gd).exp_m1()).ln_1p() / gd
                }
            }
            TimeMap::Log { ta, delta } => (t * delta / ta).ln_1p() / ((delta + ta) / ta).ln(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tabelas
// ---------------------------------------------------------------------------------------------

/// Número de intervalos da função quantil de luminosidade de cada banda.
pub const NQ: usize = 4096;
/// Tamanho máximo da tabela de atributos de cada banda.
pub const ATTR_MAX: usize = 16384;
/// Meia-largura (em unidades da CDF da banda) da janela de onde se sorteia o modelo de atributos.
pub const ATTR_WINDOW: f64 = 0.012;

/// Atributos de um modelo estelar (além da luminosidade).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Attr {
    pub teff: f32,
    pub radius: f32,
    pub kind: StarKind,
}

/// Dispersão intrínseca em log Teff aplicada NA GERAÇÃO (por tipo de estrela, índice = StarKind).
pub const TEFF_SCATTER_DEX: [f64; 6] = [0.0065, 0.008, 0.008, 0.008, 0.010, 0.0065];

/// Tabelas de uma (população, banda).
///
/// * `q`: função quantil da luminosidade V dentro da banda — `q[i]` é a luminosidade no ponto
///   `i/NQ` da CDF (decrescente). Vem da função de luminosidade SUAVIZADA analiticamente (cada
///   amostra entra como uma gaussiana com a dispersão física), logo não tem ruído de amostragem:
///   um uniforme u dá a luminosidade por interpolação linear, monotônica e contínua.
/// * `attr`: modelos de mesmo peso, ordenados por luminosidade decrescente; a estrela no ponto u
///   da CDF sorteia os atributos de um modelo na janela u ± `ATTR_WINDOW`.
#[derive(Clone, Debug, Default)]
pub struct BandTable {
    pub q: Vec<f32>,
    pub attr: Vec<Attr>,
    /// Luminosidade da amostra que originou cada entrada de `attr` (só para diagnóstico).
    pub attr_lum: Vec<f32>,
    /// Meia-largura da janela em entradas de `attr`.
    pub window: u32,
}

impl BandTable {
    pub fn is_empty(&self) -> bool {
        self.attr.is_empty()
    }
}

/// Tabelas de uma população.
#[derive(Clone, Debug)]
pub struct PopTables {
    /// Fração (em número) das estrelas da população em cada banda/nível. Soma 1.
    pub frac: [f64; NL],
    /// Σ das frações das bandas ≥ nível (estrelas do nível e de todos os mais fracos).
    pub cumfrac: [f64; NL],
    pub bands: Vec<BandTable>,
    /// `faint_lum[i]` = luminosidade V média POR ESTRELA da população (L☉V) somando só as
    /// estrelas mais fracas que M_V = FAINT_LUM_MV_MIN + i·FAINT_LUM_MV_STEP.
    pub faint_lum: Vec<f32>,
    /// A mesma cumulativa separada por temperatura: `faint_teff[i·FAINT_TEFF_N + t]` é a parte de
    /// `faint_lum[i]` depositada no nó de temperatura `t` (cada estrela reparte a sua luz entre os
    /// dois nós vizinhos com pesos lineares, exatamente como o shader interpola a LUT de cor);
    /// Σ_t = `faint_lum[i]`.
    pub faint_teff: Vec<f32>,
    /// Luminosidade V média por estrela (todas).
    pub mean_lum_v: f64,
    /// Massa média atual por estrela (M☉; anãs brancas com a massa do remanescente).
    pub mean_mass: f64,
    /// Fração das estrelas formadas que ainda existem como estrela ou anã branca.
    pub alive_frac: f64,
    /// Idade mediana (Gyr, ponderada pelo número) das estrelas de cada banda; NaN se vazia.
    pub band_age: [f64; NL],
}

impl PopTables {
    /// Luminosidade V média por estrela contando só as estrelas mais fracas que `m_v`.
    pub fn mean_lum_fainter_than(&self, m_v: f64) -> f64 {
        let f = ((m_v - FAINT_LUM_MV_MIN) / FAINT_LUM_MV_STEP).clamp(0.0, (FAINT_LUM_N - 1) as f64);
        let i = (f.floor() as usize).min(FAINT_LUM_N - 2);
        let t = f - i as f64;
        self.faint_lum[i] as f64 * (1.0 - t) + self.faint_lum[i + 1] as f64 * t
    }
}

#[derive(Clone, Copy)]
struct Sample {
    w: f64,
    mv: f64,
    teff: f32,
    radius: f32,
    kind: StarKind,
    /// Idade (Gyr).
    age: f32,
}

/// Histograma fino da função de luminosidade: M_V de `LF_MIN` a `LF_MIN + LF_N·LF_STEP`.
const LF_MIN: f64 = -13.0;
const LF_STEP: f64 = 0.005;
const LF_N: usize = 8000;
/// Classes de dispersão em M_V (mag): SP de baixa massa, SP, anãs brancas, gigantes.
const SIGMA_MV: [f64; 4] = [0.22, 0.14, 0.15, 0.12];

fn sigma_class(st: &State) -> usize {
    match st.kind {
        StarKind::MainSequence => {
            if st.mass < 0.6 {
                0
            } else {
                1
            }
        }
        StarKind::WhiteDwarf => 2,
        _ => 3,
    }
}

/// Número de estratos em log-massa e de amostras por fase.
const N_MASS: usize = 6000;
const K_MS: usize = 40;
const K_SG: usize = 12;
const K_RGB: usize = 40;
const K_HE: usize = 24;
const K_AGB: usize = 24;
const K_WD: usize = 40;
const K_MASSIVE: usize = 40;

struct Synth {
    samples: Vec<Sample>,
    /// Histogramas da função de luminosidade SEM dispersão, por classe de dispersão.
    hist: [Vec<f64>; 4],
    mass_sum: f64,
}

fn synthesize(pop: usize) -> Synth {
    let def = &POP_DEFS[pop];
    let imf = Imf::new();
    let sfh = Sfh::new(def.sfh);
    let (age_min, age_max) = (sfh.min(), sfh.max());
    let mut rng = Rng::stream(0x5356_4741_4C41_5859, pop as u64); // "SVGALAXY"
    let mut out = Synth { samples: Vec::with_capacity(N_MASS * 64), hist: std::array::from_fn(|_| vec![0.0; LF_N]), mass_sum: 0.0 };
    let (lm0, lm1) = (IMF_BREAKS[0].ln(), IMF_BREAKS[3].ln());

    let push = |st: State, w: f64, age: f64, rng: &mut Rng, out: &mut Synth| {
        if !(w > 0.0) {
            return;
        }
        let class = sigma_class(&st);
        // função de luminosidade sem dispersão (a dispersão entra depois, por convolução exata)
        let x = ((st.mv - LF_MIN) / LF_STEP - 0.5).clamp(0.0, (LF_N - 2) as f64);
        let i = x.floor() as usize;
        let f = x - i as f64;
        out.hist[class][i] += w * (1.0 - f);
        out.hist[class][i + 1] += w * f;
        out.mass_sum += w * st.mass;
        // amostra com a dispersão física em M_V (metalicidade, rotação, binárias não resolvidas...);
        // a dispersão em Teff é aplicada na geração.
        let dmv = SIGMA_MV[class] * rng.gauss4();
        let teff = 10f64.powf(st.logt);
        let lbol = 10f64.powf(st.logl - 0.4 * dmv);
        let radius = lbol.sqrt() * (TEFF_SUN / teff).powi(2);
        out.samples.push(Sample { w, mv: st.mv + dmv, teff: teff as f32, radius: radius as f32, kind: st.kind, age: age as f32 });
    };

    for i in 0..N_MASS {
        let la = lm0 + (lm1 - lm0) * i as f64 / N_MASS as f64;
        let lb = lm0 + (lm1 - lm0) * (i + 1) as f64 / N_MASS as f64;
        let w_m = imf.number(la.exp(), lb.exp());
        let m = (la + (lb - la) * rng.f64()).exp();
        let tr = Track::new(m, def);

        // Uma fase que ocupa as idades [t0, t1], com mapa de tempo `map` e `k` estratos.
        let phase = |t0: f64, t1: f64, k: usize, kmin: usize, map: TimeMap, f: &dyn Fn(f64, f64) -> State, rng: &mut Rng, out: &mut Synth| {
            let dur = t1 - t0;
            if !(dur > 0.0) || t1 <= age_min || t0 >= age_max {
                return;
            }
            let s_lo = map.s(((age_min - t0) / dur).clamp(0.0, 1.0));
            let s_hi = map.s(((age_max - t0) / dur).clamp(0.0, 1.0));
            if !(s_hi > s_lo) {
                return;
            }
            let n = ((k as f64 * (s_hi - s_lo)).ceil() as usize).max(kmin);
            for j in 0..n {
                let sa = s_lo + (s_hi - s_lo) * j as f64 / n as f64;
                let sb = s_lo + (s_hi - s_lo) * (j + 1) as f64 / n as f64;
                let w = w_m * (sfh.cdf(t0 + map.t(sb) * dur) - sfh.cdf(t0 + map.t(sa) * dur));
                let s = sa + (sb - sa) * rng.f64();
                let r = rng.f64();
                push(f(s, r), w, t0 + map.t(s) * dur, rng, out);
            }
        };

        let mut t = 0.0;
        phase(t, tr.t_ms, K_MS, K_MS, TimeMap::Linear, &|s, _| tr.ms(s), &mut rng, &mut out);
        t += tr.t_ms;
        if t >= age_max {
            continue;
        }
        if tr.massive() {
            phase(t, t + tr.t_he, K_MASSIVE, 1, TimeMap::Linear, &|s, r| tr.massive_post(s, r), &mut rng, &mut out);
            continue; // supernova: estrela de nêutrons / buraco negro, descartados
        }
        phase(t, t + tr.t_sg, K_SG, 1, TimeMap::Linear, &|s, _| tr.sgb(s), &mut rng, &mut out);
        t += tr.t_sg;
        phase(t, t + tr.t_rgb, K_RGB, 1, TimeMap::Exp(tr.rgb_gd()), &|s, _| tr.rgb(s), &mut rng, &mut out);
        t += tr.t_rgb;
        phase(t, t + tr.t_he, K_HE, 1, TimeMap::Linear, &|s, r| tr.cheb(s, r), &mut rng, &mut out);
        t += tr.t_he;
        phase(t, t + tr.t_agb, K_AGB, 1, TimeMap::Exp(tr.agb_gd()), &|s, _| tr.agb(s), &mut rng, &mut out);
        t += tr.t_agb;
        if age_max > t {
            let delta = age_max - t;
            let map = TimeMap::Log { ta: 1.0e-3, delta };
            phase(t, age_max, K_WD, 10, map, &|s, _| tr.wd(map.t(s) * delta), &mut rng, &mut out);
        }
    }
    out
}

/// Função de luminosidade suave: convolui cada histograma com a gaussiana da sua classe e soma.
fn smooth_lf(hist: &[Vec<f64>; 4]) -> Vec<f64> {
    let mut lf = vec![0.0f64; LF_N];
    for (c, h) in hist.iter().enumerate() {
        let sig = SIGMA_MV[c] / LF_STEP;
        let half = (3.5 * sig).ceil() as isize;
        let mut ker: Vec<f64> = (-half..=half).map(|d| (-0.5 * (d as f64 / sig).powi(2)).exp()).collect();
        let norm: f64 = ker.iter().sum();
        ker.iter_mut().for_each(|k| *k /= norm);
        let (first, last) = match (h.iter().position(|&v| v > 0.0), h.iter().rposition(|&v| v > 0.0)) {
            (Some(a), Some(b)) => (a, b),
            _ => continue,
        };
        for i in first..=last {
            let v = h[i];
            if v == 0.0 {
                continue;
            }
            for (d, k) in ker.iter().enumerate() {
                // massa que cairia fora da grade fica no bin da borda
                let j = (i as isize + d as isize - half).clamp(0, LF_N as isize - 1) as usize;
                lf[j] += v * k;
            }
        }
    }
    lf
}

fn build_tables(pop: usize) -> PopTables {
    let Synth { samples, hist, mass_sum } = synthesize(pop);
    let lf = smooth_lf(&hist);
    let total: f64 = lf.iter().sum();
    let bin_mv = |i: usize| LF_MIN + i as f64 * LF_STEP; // borda brilhante do bin i

    // Amostras (com dispersão) por banda, para os atributos.
    let mut by_band: Vec<Vec<(f64, u32)>> = vec![Vec::new(); NL];
    for (i, s) in samples.iter().enumerate() {
        by_band[band_level(s.mv) as usize].push((s.mv, i as u32));
    }

    let mut frac = [0.0; NL];
    let band_age: [f64; NL] = std::array::from_fn(|l| {
        let mut v: Vec<(f32, f64)> = by_band[l].iter().map(|e| (samples[e.1 as usize].age, samples[e.1 as usize].w)).collect();
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let half = 0.5 * v.iter().map(|e| e.1).sum::<f64>();
        let mut acc = 0.0;
        v.iter().find(|e| {
            acc += e.1;
            acc >= half
        })
        .map_or(f64::NAN, |e| e.0 as f64)
    });
    let mut bands: Vec<BandTable> = Vec::with_capacity(NL);
    for l in 0..NL {
        // bins da banda: [b0, b1)
        let b0 = if l == 0 { 0 } else { (((sv_core::octree::band_bright_mag(l as u8) - LF_MIN) / LF_STEP).round() as usize).min(LF_N) };
        let b1 = if l == NL - 1 { LF_N } else { (((sv_core::octree::band_faint_mag(l as u8) - LF_MIN) / LF_STEP).round() as usize).min(LF_N) };
        let mass: f64 = lf[b0..b1].iter().sum();
        let v = &mut by_band[l];
        if !(mass > 0.0) || v.is_empty() {
            bands.push(BandTable::default());
            continue;
        }
        frac[l] = mass;
        // limites de luminosidade seguros (em f32 a magnitude recalculada tem de cair na banda)
        let l_hi = if l == 0 { f64::INFINITY } else { lum_v_from_abs_mag(sv_core::octree::band_bright_mag(l as u8)) * (1.0 - 2e-6) };
        let l_lo = if l == NL - 1 { 0.0 } else { lum_v_from_abs_mag(sv_core::octree::band_faint_mag(l as u8)) * (1.0 + 2e-6) };
        // função quantil: caminha os bins do brilhante para o fraco
        let mut q = Vec::with_capacity(NQ + 1);
        let mut b = b0;
        let mut acc = 0.0; // massa acumulada antes do bin b
        for i in 0..=NQ {
            let target = mass * i as f64 / NQ as f64;
            while b < b1 - 1 && (lf[b] == 0.0 || acc + lf[b] < target - 1e-9 * mass) {
                acc += lf[b];
                b += 1;
            }
            let f = if lf[b] > 0.0 { ((target - acc) / lf[b]).clamp(0.0, 1.0) } else { 0.0 };
            let mv = bin_mv(b) + f * LF_STEP;
            q.push(lum_v_from_abs_mag(mv).clamp(l_lo, l_hi) as f32);
        }
        // garante monotonia estrita não crescente após o arredondamento
        for i in 1..=NQ {
            if q[i] > q[i - 1] {
                q[i] = q[i - 1];
            }
        }
        // tabela de atributos: reamostragem sistemática de mesmo peso, do brilhante para o fraco
        v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let wsum: f64 = v.iter().map(|e| samples[e.1 as usize].w).sum();
        let na = (2 * v.len()).clamp(64, ATTR_MAX);
        let mut attr = Vec::with_capacity(na);
        let mut attr_lum = Vec::with_capacity(na);
        let mut j = 0usize;
        let mut c = samples[v[0].1 as usize].w; // peso acumulado até a amostra j, inclusive
        for t in 0..na {
            let target = (t as f64 + 0.5) / na as f64 * wsum;
            while c < target && j + 1 < v.len() {
                j += 1;
                c += samples[v[j].1 as usize].w;
            }
            let s = &samples[v[j].1 as usize];
            attr.push(Attr { teff: s.teff, radius: s.radius, kind: s.kind });
            attr_lum.push(lum_v_from_abs_mag(s.mv) as f32);
        }
        let window = ((ATTR_WINDOW * na as f64).round() as u32).max(1);
        bands.push(BandTable { q, attr, attr_lum, window });
    }
    let fsum: f64 = frac.iter().sum();
    frac.iter_mut().for_each(|f| *f /= fsum);
    let mut cumfrac = [0.0; NL];
    let mut run = 0.0;
    for l in (0..NL).rev() {
        run += frac[l];
        cumfrac[l] = run;
    }
    let (faint_lum, faint_teff, mean_lum_v) = faint_tables(&frac, &bands);
    // fração viva = soma dos pesos (a IMF e a SFH estão normalizadas a 1)
    PopTables { frac, cumfrac, bands, faint_lum, faint_teff, mean_lum_v, mean_mass: mass_sum / total, alive_frac: total, band_age }
}

/// Posição (fracionária, 0..=255) de uma temperatura na escala dos nós da LUT de cor.
#[inline]
pub fn teff_node(teff: f64) -> f64 {
    let (t0, t1) = (sv_core::types::TEFF_CODE_MIN_K as f64, sv_core::types::TEFF_CODE_MAX_K as f64);
    ((teff.max(1.0) / t0).ln() / (t1 / t0).ln()).clamp(0.0, 1.0) * (FAINT_TEFF_N - 1) as f64
}

/// Luz acumulada das estrelas mais fracas que cada M_V da grade, total e por nó de temperatura,
/// calculada das MESMAS tabelas que a geração usa (fração da banda × função quantil `q` linear por
/// trechos × modelo de atributos da célula u), e não da amostra do popsyn: a soma das
/// luminosidades das estrelas geradas mais fracas que M converge exatamente para contagem ×
/// tabela. (Aproximações, só na cor: ignora a janela ±`ATTR_WINDOW` do sorteio de atributos e a
/// dispersão de Teff da geração, ambas de média ~nula.) Devolve (faint_lum, faint_teff, média).
fn faint_tables(frac: &[f64; NL], bands: &[BandTable]) -> (Vec<f32>, Vec<f32>, f64) {
    let mut cum = vec![0.0f32; FAINT_LUM_N * FAINT_TEFF_N];
    let mut lum = vec![0.0f32; FAINT_LUM_N];
    let mut run = [0.0f64; FAINT_TEFF_N];
    let col_lum = |i: usize| lum_v_from_abs_mag(FAINT_LUM_MV_MIN + i as f64 * FAINT_LUM_MV_STEP);
    // próxima coluna a fechar (da mais fraca para a mais brilhante) e a luminosidade do seu corte
    let mut col = FAINT_LUM_N;
    let mut snapshot = |col: usize, run: &[f64; FAINT_TEFF_N], extra: f64, node: f64| {
        let row = &mut cum[col * FAINT_TEFF_N..(col + 1) * FAINT_TEFF_N];
        let mut sum = 0.0;
        for t in 0..FAINT_TEFF_N {
            row[t] = run[t] as f32;
            sum += run[t];
        }
        let i = (node as usize).min(FAINT_TEFF_N - 2);
        let f = node - i as f64;
        row[i] += (extra * (1.0 - f)) as f32;
        row[i + 1] += (extra * f) as f32;
        lum[col] = (sum + extra) as f32;
    };
    let mut fq = vec![0.0f64; NQ + 1];
    for l in (0..NL).rev() {
        let tab = &bands[l];
        if tab.is_empty() || !(frac[l] > 0.0) {
            continue;
        }
        let q = &tab.q;
        // F(u) = ∫₀ᵘ L(u') du' da função quantil (linear por trechos, como na geração)
        for j in 0..NQ {
            fq[j + 1] = fq[j] + 0.5 * (q[j] as f64 + q[j + 1] as f64) / NQ as f64;
        }
        let lum_at = |u: f64| {
            let x = u * NQ as f64;
            let j = (x as usize).min(NQ - 1);
            q[j] as f64 + (q[j + 1] as f64 - q[j] as f64) * (x - j as f64)
        };
        let int_to = |u: f64| {
            let x = u * NQ as f64;
            let j = (x as usize).min(NQ - 1);
            let t = x - j as f64;
            fq[j] + (q[j] as f64 * t + 0.5 * (q[j + 1] as f64 - q[j] as f64) * t * t) / NQ as f64
        };
        // u em que a luminosidade cai a `lc` (q é não crescente)
        let u_of = |lc: f64| {
            let j = q.partition_point(|&v| v as f64 > lc); // primeiro nó com L ≤ lc
            if j == 0 {
                return 0.0;
            }
            if j > NQ {
                return 1.0;
            }
            let (a, b) = (q[j - 1] as f64, q[j] as f64);
            ((j - 1) as f64 + if a > b { (a - lc) / (a - b) } else { 1.0 }) / NQ as f64
        };
        let na = tab.attr.len();
        for k in (0..na).rev() {
            let (u0, u1) = (k as f64 / na as f64, (k + 1) as f64 / na as f64);
            let node = teff_node(tab.attr[k].teff as f64);
            let top = lum_at(u0);
            // fecha as colunas cujo corte cai nesta célula ou entre ela e a anterior (mais fraca).
            // A coluna 0 só fecha no fim, com TODA a luz: as raras supergigantes mais brilhantes
            // que M_V = −12 (~1e−5 da luz da população jovem) entram nela, de modo que o
            // CLAMP_TO_EDGE abaixo da primeira coluna dá exatamente o total.
            while col > 1 && col_lum(col - 1) <= top {
                col -= 1;
                let uc = u_of(col_lum(col)).clamp(u0, u1);
                snapshot(col, &run, frac[l] * (int_to(u1) - int_to(uc)), node);
            }
            let w = frac[l] * (int_to(u1) - int_to(u0));
            let i = (node as usize).min(FAINT_TEFF_N - 2);
            let f = node - i as f64;
            run[i] += w * (1.0 - f);
            run[i + 1] += w * f;
        }
    }
    while col > 0 {
        col -= 1;
        snapshot(col, &run, 0.0, 0.0);
    }
    (lum, cum, run.iter().sum())
}

/// Constrói as tabelas das `N_POP` populações (em paralelo; resultado determinístico).
pub fn build_all() -> Vec<PopTables> {
    (0..N_POP).into_par_iter().map(build_tables).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_core::photometry::abs_mag_from_lum_v;

    #[test]
    fn timemap_roundtrip() {
        for map in [TimeMap::Linear, TimeMap::Exp(5.3), TimeMap::Exp(0.4), TimeMap::Log { ta: 1e-3, delta: 7.5 }] {
            for i in 0..=20 {
                let s = i as f64 / 20.0;
                let t = map.t(s);
                assert!((0.0..=1.0 + 1e-12).contains(&t));
                assert!((map.s(t) - s).abs() < 1e-9, "{s} {t}");
            }
        }
    }

    #[test]
    fn sun_and_fractions() {
        let tr = Track::new(1.0, &POP_DEFS[2]);
        let s = tr.ms(0.46);
        assert!((s.mv - 4.83).abs() < 0.25, "M_V do Sol = {}", s.mv);
        let t = build_all();
        for p in &t {
            let sum: f64 = p.frac.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9);
            assert!(p.alive_frac > 0.95 && p.alive_frac <= 1.0 + 1e-9, "{}", p.alive_frac);
            for (l, b) in p.bands.iter().enumerate() {
                assert_eq!(b.is_empty(), p.frac[l] == 0.0);
                assert!(b.q.windows(2).all(|w| w[0] >= w[1]));
                for &lum in &b.q {
                    assert_eq!(band_level(abs_mag_from_lum_v(lum as f64)) as usize, l, "lum {lum} fora da banda {l}");
                }
            }
        }
    }

    /// Sequência principal inferior: M_V × Teff contra valores conhecidos (Pecaut & Mamajek).
    #[test]
    fn lower_main_sequence() {
        let def = &POP_DEFS[2];
        for &(m, teff, mv) in &[(0.57, 3850.0, 8.9), (0.23, 3210.0, 12.8), (0.102, 2810.0, 16.6)] {
            let tr = Track::new(m, def);
            let s = tr.ms((5.0 / tr.t_ms).min(0.45));
            assert!((10f64.powf(s.logt) / teff - 1.0).abs() < 0.02 && (s.mv - mv).abs() < 0.15, "m={m}: {} K, M_V {}", 10f64.powf(s.logt), s.mv);
        }
    }
}
