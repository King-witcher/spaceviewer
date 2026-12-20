//! O céu visto do Sol: extinção tabelada, completeza do catálogo e distâncias estatísticas.
//!
//! O catálogo real (HYG) e as estrelas procedurais precisam se somar sem fronteira: onde o
//! catálogo tem uma estrela, a procedural correspondente não pode existir, e onde ele não chega a
//! procedural responde. Três peças:
//!
//! * [`sun_av`]: extinção A_V do Sol até qualquer ponto, tabelada (direção × log distância) a
//!   partir do mesmo modelo de poeira do render. Serve para desavermelhar o catálogo (a magnitude
//!   absoluta do HYG é a OBSERVADA, com a poeira) e para saber a magnitude observada de uma
//!   procedural.
//! * [`SunFilter`]: completeza do catálogo p(m_obs, d) — fração das estrelas que o modelo prevê
//!   com magnitude observada m_obs e distância d que o catálogo efetivamente tem, estimada pela
//!   razão entre a contagem do catálogo e a integral do modelo (densidade × função de
//!   luminosidade × extinção) em cada caixa (m_obs, log d). Uma procedural é mantida com
//!   probabilidade 1 − p (afinamento de um processo de Poisson): catálogo + procedurais reproduz,
//!   em média, a contagem do modelo em toda caixa, e as procedurais ficam onde o catálogo falta —
//!   longe do Sol, ou fracas demais para os levantamentos. Mais brilhante que `m_complete`
//!   (magnitude observada), nenhuma procedural sobrevive: ali o catálogo é o céu.
//! * [`Galaxy::estimate_distance`]: distância de uma estrela do catálogo sem paralaxe útil, pela
//!   posterior bayesiana d | (V, tipo espectral, direção, paralaxe < limite) com o próprio modelo
//!   como prior (densidade × d², função de luminosidade da população condicionada ao tipo,
//!   extinção na linha de visada).

use std::sync::OnceLock;

use glam::DVec3;
use rayon::prelude::*;
use sv_core::frame::SUN_POS;
use sv_core::octree::splitmix64;
use sv_core::photometry::M_SUN_V;
use sv_core::{Star, StarKind};

use crate::model::{self, N_POP};
use crate::popsyn::{PopTables, NQ};
use crate::Galaxy;

// ------------------------------------------------------------------------- extinção do Sol

/// Células em longitude (uniformes) e em sin b (uniformes: células de mesma área).
const EXT_NL: usize = 128;
const EXT_NB: usize = 64;
/// Nós em log10 d: d_k = 10^(k·EXT_DLOG) pc, k = 0..EXT_NK (1 pc a 63 kpc).
const EXT_DLOG: f64 = 0.025;
const EXT_NK: usize = 193;

/// A_V (mag) do Sol a d_k em cada direção: `av[(j·EXT_NL + i)·EXT_NK + k]`.
pub struct SunExtinction {
    av: Vec<f32>,
}

#[inline]
fn cell_dir(i: usize, j: usize) -> DVec3 {
    let l = (i as f64 + 0.5) / EXT_NL as f64 * std::f64::consts::TAU;
    let s = (j as f64 + 0.5) / EXT_NB as f64 * 2.0 - 1.0;
    let c = (1.0 - s * s).max(0.0).sqrt();
    DVec3::new(c * l.cos(), c * l.sin(), s)
}

#[inline]
fn node_d(k: usize) -> f64 {
    10f64.powf(k as f64 * EXT_DLOG)
}

impl SunExtinction {
    fn build() -> SunExtinction {
        let t0 = std::time::Instant::now();
        let m = model::model();
        let rows: Vec<Vec<f32>> = (0..EXT_NL * EXT_NB)
            .into_par_iter()
            .map(|c| {
                let dir = cell_dir(c % EXT_NL, c / EXT_NL);
                let mut out = Vec::with_capacity(EXT_NK);
                // regra do ponto médio com passo ≤ max(2 pc, 2.5% de d); acima de |z| = 2.5 kpc,
                // indo para longe do plano, a poeira é desprezível (escala de altura ≤ ~300 pc)
                let (mut a, mut d0) = (0.0f64, 0.0f64);
                for k in 0..EXT_NK {
                    let d1 = node_d(k);
                    if (SUN_POS.z + dir.z * d0) * dir.z.signum() > 2500.0 {
                        out.push(a as f32);
                        continue;
                    }
                    let n = ((d1 - d0) / (0.025 * d1).max(2.0)).ceil().max(1.0) as usize;
                    let h = (d1 - d0) / n as f64;
                    for s in 0..n {
                        a += h * m.dust_av_per_pc(SUN_POS + dir * (d0 + (s as f64 + 0.5) * h));
                    }
                    out.push(a as f32);
                    d0 = d1;
                }
                out
            })
            .collect();
        log::info!("sv-galaxy: extinção vista do Sol tabelada em {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        SunExtinction { av: rows.concat() }
    }

    /// Coordenadas contínuas da direção (unitária) na grade: (i, j) com centros nos inteiros.
    #[inline]
    fn grid_of(dir: DVec3) -> (f64, f64) {
        let l = dir.y.atan2(dir.x).rem_euclid(std::f64::consts::TAU);
        (l / std::f64::consts::TAU * EXT_NL as f64 - 0.5, (dir.z.clamp(-1.0, 1.0) + 1.0) * 0.5 * EXT_NB as f64 - 0.5)
    }

    #[inline]
    fn at(&self, i: usize, j: usize, k: usize) -> f64 {
        self.av[(j * EXT_NL + i) * EXT_NK + k] as f64
    }

    /// A_V (mag) do Sol até `pos`.
    pub fn av(&self, pos: DVec3) -> f64 {
        let v = pos - SUN_POS;
        let d = v.length();
        if !(d > 0.0) {
            return 0.0;
        }
        let (fi, fj) = Self::grid_of(v / d);
        let (i0f, j0f) = (fi.floor(), fj.floor());
        let (ti, tj) = (fi - i0f, fj - j0f);
        let i0 = (i0f as i64).rem_euclid(EXT_NL as i64) as usize;
        let i1 = (i0 + 1) % EXT_NL;
        let j0 = (j0f.max(0.0) as usize).min(EXT_NB - 1);
        let j1 = ((j0f + 1.0).max(0.0) as usize).min(EXT_NB - 1);
        let tj = if j0f < 0.0 || j0f + 1.0 > (EXT_NB - 1) as f64 { 0.0 } else { tj };
        let fk = d.log10() / EXT_DLOG;
        let (k0, tk, scale) = if fk <= 0.0 {
            (0, 0.0, d) // abaixo de 1 pc: linear em d
        } else if fk >= (EXT_NK - 1) as f64 {
            (EXT_NK - 2, 1.0, 1.0)
        } else {
            (fk as usize, fk.fract(), 1.0)
        };
        let s = |k: usize| {
            let a = self.at(i0, j0, k) * (1.0 - ti) + self.at(i1, j0, k) * ti;
            let b = self.at(i0, j1, k) * (1.0 - ti) + self.at(i1, j1, k) * ti;
            a * (1.0 - tj) + b * tj
        };
        (s(k0) * (1.0 - tk) + s((k0 + 1).min(EXT_NK - 1)) * tk) * scale
    }
}

/// Tabela global (construída na primeira chamada, ~0.2 s em paralelo no pool do rayon). Chame
/// uma vez fora de closures paralelas antes de usá-la nelas: a construção dentro de um thread do
/// pool deixa os outros bloqueados esperando e roda praticamente serial.
pub fn sun_extinction() -> &'static SunExtinction {
    static T: OnceLock<SunExtinction> = OnceLock::new();
    T.get_or_init(SunExtinction::build)
}

/// Extinção A_V (mag) do Sol até `pos`, pelo modelo de poeira (tabelado; ver [`SunExtinction`]).
pub fn sun_av(pos: DVec3) -> f64 {
    sun_extinction().av(pos)
}

// -------------------------------------------------------------- funções de luminosidade

/// Grade de M_V das funções de luminosidade acumuladas.
const LF_M0: f64 = -15.0;
const LF_DM: f64 = 0.02;
const LF_N: usize = 2251; // até +30

/// Fração acumulada C(M) = P(M_V < M) de cada população, em `LF_N` nós.
fn cumulative_lfs(pops: &[PopTables]) -> Vec<Vec<f64>> {
    pops.iter()
        .map(|t| {
            let mut h = vec![0.0f64; LF_N];
            let mv = |lum: f32| M_SUN_V - 2.5 * (lum.max(1e-30) as f64).log10();
            for (b, tab) in t.bands.iter().enumerate() {
                if tab.q.len() < NQ + 1 || t.frac[b] <= 0.0 {
                    continue;
                }
                let w = t.frac[b] / NQ as f64;
                // cada intervalo da função quantil tem massa 1/NQ, distribuída uniformemente em M
                for k in 0..NQ {
                    let (a, c) = (mv(tab.q[k]), mv(tab.q[k + 1]));
                    const SUB: usize = 4;
                    for s in 0..SUB {
                        let m = a + (c - a) * (s as f64 + 0.5) / SUB as f64;
                        let i = (((m - LF_M0) / LF_DM).floor().max(0.0) as usize).min(LF_N - 2);
                        h[i + 1] += w / SUB as f64;
                    }
                }
            }
            for i in 1..LF_N {
                h[i] += h[i - 1];
            }
            h
        })
        .collect()
}

#[inline]
fn lf_at(c: &[f64], m: f64) -> f64 {
    let f = (m - LF_M0) / LF_DM;
    if f <= 0.0 {
        return 0.0;
    }
    if f >= (LF_N - 1) as f64 {
        return c[LF_N - 1];
    }
    let i = f as usize;
    c[i] + (c[i + 1] - c[i]) * (f - i as f64)
}

// ------------------------------------------------------------------- completeza do catálogo

/// Caixas de magnitude observada (a partir de `m_complete`) e de log10 d (a partir de 1 pc).
const FM_DM: f64 = 0.25;
const FM_N: usize = 56;
const FD_DLOG: f64 = 0.1;
const FD_N: usize = 48;

/// Afinamento das procedurais pela completeza do catálogo vista do Sol (ver o módulo).
#[derive(Clone, Debug)]
pub struct SunFilter {
    m_complete: f64,
    /// p(m_obs, d) nos centros das caixas: `p[im·FD_N + id]`.
    p: Vec<f32>,
    /// Por caixa de distância: magnitude observada a partir da qual p = 0 em todas as distâncias
    /// ≥ a da caixa (corte rápido: a extinção só enfraquece, então m_obs ≥ m sem poeira).
    m_free_from: Vec<f64>,
    /// Contagens (catálogo, modelo) por caixa, para diagnóstico.
    pub counts: Vec<(f64, f64)>,
}

impl SunFilter {
    /// Constrói a tabela comparando o catálogo (estrelas com luminosidade INTRÍNSECA, já
    /// desavermelhadas) com a integral do modelo vista do Sol.
    pub(crate) fn new(pops: &[PopTables], grid_model: &model::Model, catalog: &[Star], m_complete: f64) -> SunFilter {
        let t0 = std::time::Instant::now();
        let ext = sun_extinction();
        let lfs = cumulative_lfs(pops);
        let edges: Vec<f64> = (0..=FM_N).map(|i| m_complete + i as f64 * FM_DM).collect();
        // modelo: Σ direções (metade da resolução da tabela de extinção) × nós de distância
        const STRIDE: usize = 2;
        let (nl, nb) = (EXT_NL / STRIDE, EXT_NB / STRIDE);
        let d_omega = 4.0 * std::f64::consts::PI / (nl * nb) as f64;
        let model_counts = (0..nl * nb)
            .into_par_iter()
            .fold(
                || vec![0.0f64; FM_N * FD_N],
                |mut acc, c| {
                    let (ci, cj) = (c % nl, c / nl);
                    // direção no centro do bloco STRIDE×STRIDE; extinção média do bloco
                    let l = (ci as f64 + 0.5) / nl as f64 * std::f64::consts::TAU;
                    let s = (cj as f64 + 0.5) / nb as f64 * 2.0 - 1.0;
                    let cc = (1.0 - s * s).max(0.0).sqrt();
                    let dir = DVec3::new(cc * l.cos(), cc * l.sin(), s);
                    for k in 0..EXT_NK {
                        let d = node_d(k);
                        let id = ((d.log10() / FD_DLOG) as usize).min(FD_N - 1);
                        // trapézio em ln d (meio peso nas pontas)
                        let wk = if k == 0 || k == EXT_NK - 1 { 0.5 } else { 1.0 };
                        let dv = d_omega * d * d * d * std::f64::consts::LN_10 * EXT_DLOG * wk;
                        let rho = grid_model.density(SUN_POS + dir * d);
                        let mut a = 0.0;
                        for di in 0..STRIDE {
                            for dj in 0..STRIDE {
                                a += ext.at(ci * STRIDE + di, cj * STRIDE + dj, k);
                            }
                        }
                        let shift = 5.0 * d.log10() - 5.0 + a / (STRIDE * STRIDE) as f64;
                        for p in 0..N_POP {
                            let w = rho[p] * dv;
                            if !(w > 0.0) {
                                continue;
                            }
                            let lf = &lfs[p];
                            let mut prev = lf_at(lf, edges[0] - shift);
                            for im in 0..FM_N {
                                let next = lf_at(lf, edges[im + 1] - shift);
                                acc[im * FD_N + id] += w * (next - prev);
                                prev = next;
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(|| vec![0.0f64; FM_N * FD_N], |mut a, b| {
                a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                a
            });
        let mut cat_counts = vec![0.0f64; FM_N * FD_N];
        for s in catalog {
            let d = s.pos.distance(SUN_POS);
            if !(d > 0.0) {
                continue;
            }
            let m = s.abs_mag() + 5.0 * d.log10() - 5.0 + ext.av(s.pos);
            let im = ((m - m_complete) / FM_DM).floor();
            if im < 0.0 || im >= FM_N as f64 {
                continue;
            }
            let id = ((d.log10().max(0.0) / FD_DLOG) as usize).min(FD_N - 1);
            cat_counts[im as usize * FD_N + id] += 1.0;
        }
        // suavização 1-2-1 nos dois eixos (o ruído de Poisson das caixas pequenas some sem
        // borrar a fronteira de ~1 kpc das paralaxes)
        let smooth = |v: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; v.len()];
            for im in 0..FM_N {
                for id in 0..FD_N {
                    let (mut s, mut w) = (0.0, 0.0);
                    for dm in -1i64..=1 {
                        for dd in -1i64..=1 {
                            let (a, b) = (im as i64 + dm, id as i64 + dd);
                            if a < 0 || b < 0 || a >= FM_N as i64 || b >= FD_N as i64 {
                                continue;
                            }
                            let k = (2 - dm.abs()) as f64 * (2 - dd.abs()) as f64;
                            s += k * v[a as usize * FD_N + b as usize];
                            w += k;
                        }
                    }
                    out[im * FD_N + id] = s / w;
                }
            }
            out
        };
        let (cs, ms) = (smooth(&cat_counts), smooth(&model_counts));
        let p: Vec<f32> = cs.iter().zip(&ms).map(|(&c, &m)| if m > 0.0 { (c / m).clamp(0.0, 1.0) as f32 } else if c > 0.0 { 1.0 } else { 0.0 }).collect();
        // corte rápido por caixa de distância
        let mut m_free_from = vec![m_complete; FD_N];
        for id in 0..FD_N {
            let last = (0..FM_N).rev().find(|&im| p[im * FD_N + id] > 0.0);
            // + 1 caixa pela interpolação entre centros
            m_free_from[id] = last.map_or(m_complete + FM_DM, |im| m_complete + (im as f64 + 2.0) * FM_DM);
        }
        for id in (0..FD_N - 1).rev() {
            m_free_from[id] = m_free_from[id].max(m_free_from[id + 1]);
        }
        log::info!("sv-galaxy: completeza do catálogo vista do Sol em {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let counts = cat_counts.into_iter().zip(model_counts).collect();
        SunFilter { m_complete, p, m_free_from, counts }
    }

    pub fn m_complete(&self) -> f64 {
        self.m_complete
    }

    #[inline]
    fn d_bin(d: f64) -> usize {
        ((d.max(1.0).log10() / FD_DLOG) as usize).min(FD_N - 1)
    }

    /// Alguma estrela com luminosidade ≤ `lum_max` a distância ≥ `d_min` do Sol pode ser afinada?
    #[inline]
    pub fn may_drop(&self, lum_max: f64, d_min: f64) -> bool {
        let m0 = M_SUN_V - 2.5 * lum_max.log10() + 5.0 * d_min.max(1e-3).log10() - 5.0;
        m0 < self.m_free_from[Self::d_bin(d_min)]
    }

    /// Completeza p(m_obs, d) interpolada (bilinear nos centros das caixas).
    pub fn completeness(&self, m_obs: f64, d: f64) -> f64 {
        if m_obs < self.m_complete {
            return 1.0;
        }
        let fm = ((m_obs - self.m_complete) / FM_DM - 0.5).clamp(0.0, (FM_N - 1) as f64);
        let fd = (d.max(1.0).log10() / FD_DLOG - 0.5).clamp(0.0, (FD_N - 1) as f64);
        let (im, id) = ((fm as usize).min(FM_N - 2), (fd as usize).min(FD_N - 2));
        let (tm, td) = (fm - im as f64, fd - id as f64);
        let at = |a: usize, b: usize| self.p[a * FD_N + b] as f64;
        let lo = at(im, id) * (1.0 - td) + at(im, id + 1) * td;
        let hi = at(im + 1, id) * (1.0 - td) + at(im + 1, id + 1) * td;
        lo * (1.0 - tm) + hi * tm
    }

    /// A procedural de luminosidade `lum` em `pos` sobrevive? Determinístico: o sorteio vem dos
    /// bits da posição.
    #[inline]
    pub fn keep(&self, lum: f64, pos: DVec3) -> bool {
        let d = pos.distance(SUN_POS);
        let m0 = M_SUN_V - 2.5 * lum.log10() + 5.0 * d.max(1e-3).log10() - 5.0;
        if m0 >= self.m_free_from[Self::d_bin(d)] {
            return true;
        }
        let m = m0 + sun_av(pos);
        if m < self.m_complete {
            return false;
        }
        let p = self.completeness(m, d);
        if p <= 0.0 {
            return true;
        }
        let h = splitmix64(pos.x.to_bits() ^ pos.y.to_bits().rotate_left(21) ^ pos.z.to_bits().rotate_left(42) ^ 0x5EED_C0DE);
        let u = (h >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        u >= p
    }
}

// ------------------------------------------------------- distância de estrelas sem paralaxe

/// Funções de luminosidade condicionadas ao tipo: por população, classe de luminosidade
/// (anã, subgigante, gigante, supergigante, anã branca) e log Teff, densidade em M_V.
pub(crate) struct CondLf {
    /// `h[((p·NK_C + c)·NT + t)·NM + m]`: fração da população (por mag) na caixa.
    h: Vec<f32>,
}

const NK_C: usize = 5;
const CT0: f64 = 3.3;
const CDT: f64 = 0.02;
const NT: usize = 80;
const CM0: f64 = -12.0;
const CDM: f64 = 0.1;
const NM: usize = 320;

#[inline]
fn kind_class(k: StarKind) -> usize {
    match k {
        StarKind::MainSequence | StarKind::BrownDwarf => 0,
        StarKind::Subgiant => 1,
        StarKind::Giant => 2,
        StarKind::Supergiant => 3,
        StarKind::WhiteDwarf => 4,
    }
}

impl CondLf {
    fn new(pops: &[PopTables]) -> CondLf {
        let mut h = vec![0.0f32; N_POP * NK_C * NT * NM];
        for (p, t) in pops.iter().enumerate() {
            for (b, tab) in t.bands.iter().enumerate() {
                let n = tab.attr.len();
                if n == 0 || t.frac[b] <= 0.0 {
                    continue;
                }
                let w = t.frac[b] / n as f64 / CDM;
                for (a, &lum) in tab.attr.iter().zip(&tab.attr_lum) {
                    let mv = M_SUN_V - 2.5 * (lum.max(1e-30) as f64).log10();
                    let im = ((mv - CM0) / CDM).floor();
                    let it = (((a.teff.max(1.0) as f64).log10() - CT0) / CDT).floor().clamp(0.0, (NT - 1) as f64) as usize;
                    if im < 0.0 || im >= NM as f64 {
                        continue;
                    }
                    let c = kind_class(a.kind);
                    h[((p * NK_C + c) * NT + it) * NM + im as usize] += w as f32;
                }
            }
        }
        CondLf { h }
    }
}

/// Erro de paralaxe (mas) típico do Hipparcos na magnitude V: ~0.25 mas até V = 6, crescendo
/// como o ruído de fótons (× 10^(0.2·ΔV)) — ≈ 0.6 mas em V = 8 e 1 mas em V = 9, como nos erros
/// formais da nova redução (van Leeuwen 2007).
pub fn hipparcos_parallax_error_mas(v: f64) -> f64 {
    (0.25 * 10f64.powf(0.2 * (v - 6.0))).clamp(0.25, 3.0)
}

/// Paralaxe (mas) abaixo da qual o HYG não dá distância (a maior distância válida é 990 pc).
pub const HYG_MIN_PARALLAX_MAS: f64 = 1.0;

/// Indícios de uma estrela de catálogo sem paralaxe útil.
#[derive(Clone, Copy, Debug)]
pub struct DistanceQuery {
    /// Direção (mundo, unitária) Sol → estrela.
    pub dir: DVec3,
    /// Magnitude aparente V observada.
    pub v: f64,
    /// B−V observado (avermelhado), se houver.
    pub bv: Option<f64>,
    /// Teff do tipo espectral (sem avermelhamento), se houver.
    pub teff_spect: Option<f64>,
    /// Classe de luminosidade do tipo espectral, se houver.
    pub kind: Option<StarKind>,
    /// Uniforme em [0, 1) para sortear a distância da posterior.
    pub u: f64,
}

impl Galaxy {
    fn cond_lf(&self) -> &CondLf {
        self.cond_lf.get_or_init(|| CondLf::new(&self.pops))
    }

    /// Distância (pc) e A_V (mag) sorteadas da posterior p(d | V, tipo, direção, paralaxe medida
    /// < [`HYG_MIN_PARALLAX_MAS`]) ∝ d³ · Σ_pop ρ_pop(d) · φ_pop(M_V(d) | tipo) · P(ϖ_obs < ϖ_min | d)
    /// (elemento de volume em ln d), com M_V(d) = V − 5 log10(d/10) − A_V(d). O tipo entra pela
    /// classe de luminosidade (as outras pesam 2%) e pela Teff (núcleo gaussiano de 0.04 dex no
    /// tipo espectral; do B−V desavermelhado em cada d, 0.08 dex). `None` se a posterior for nula.
    pub fn estimate_distance(&self, q: &DistanceQuery) -> Option<(f64, f64)> {
        let lf = self.cond_lf();
        let ext = sun_extinction();
        let sigma = hipparcos_parallax_error_mas(q.v);
        let kw: [f64; NK_C] = match q.kind {
            Some(k) => std::array::from_fn(|c| if c == kind_class(k) { 1.0 } else { 0.02 }),
            None => [1.0; NK_C],
        };
        let k_lo = (1.0 / EXT_DLOG) as usize; // 10 pc
        let mut w = vec![0.0f64; EXT_NK];
        let mut tw = [0.0f64; NT];
        for k in k_lo..EXT_NK {
            let d = node_d(k);
            let pos = SUN_POS + q.dir * d;
            let a = ext.av(pos);
            let mv = q.v - 5.0 * d.log10() + 5.0 - a;
            let im = ((mv - CM0) / CDM).floor();
            if im < 0.0 || im >= NM as f64 {
                continue;
            }
            let im = im as usize;
            // seleção: paralaxe medida abaixo do limite do HYG
            let sel = norm_cdf((HYG_MIN_PARALLAX_MAS - 1000.0 / d) / sigma);
            if sel < 1e-12 {
                continue;
            }
            // núcleo em log Teff
            let (t_c, t_s) = match (q.teff_spect, q.bv) {
                (Some(t), _) => (t.log10(), 0.04),
                (None, Some(bv)) => (sv_core::stellar::teff_from_bv(bv - a / 3.1).log10(), 0.08),
                _ => (0.0, 0.0),
            };
            let (t0, t1) = if t_s > 0.0 {
                let f = |x: f64| ((x - CT0) / CDT).floor().clamp(0.0, (NT - 1) as f64) as usize;
                let (a0, a1) = (f(t_c - 3.0 * t_s), f(t_c + 3.0 * t_s));
                for t in a0..=a1 {
                    let x = (CT0 + (t as f64 + 0.5) * CDT - t_c) / t_s;
                    tw[t] = (-0.5 * x * x).exp();
                }
                (a0, a1)
            } else {
                tw.fill(1.0);
                (0, NT - 1)
            };
            let rho = self.grid.model.density(pos);
            let mut phi = 0.0;
            for p in 0..N_POP {
                if !(rho[p] > 0.0) {
                    continue;
                }
                let mut s = 0.0;
                for c in 0..NK_C {
                    let base = (p * NK_C + c) * NT;
                    let mut sc = 0.0;
                    for t in t0..=t1 {
                        sc += tw[t] * lf.h[(base + t) * NM + im] as f64;
                    }
                    s += kw[c] * sc;
                }
                phi += rho[p] * s;
            }
            w[k] = d * d * d * phi * sel;
        }
        let total: f64 = w.iter().sum();
        if !(total > 0.0) {
            return None;
        }
        // inversa da CDF: massa de cada nó espalhada uniformemente em ±meio passo de log d
        let target = q.u.clamp(0.0, 1.0 - 1e-12) * total;
        let mut acc = 0.0;
        for k in 0..EXT_NK {
            if acc + w[k] > target && w[k] > 0.0 {
                let f = (target - acc) / w[k];
                let d = 10f64.powf((k as f64 + f - 0.5) * EXT_DLOG);
                let a = ext.av(SUN_POS + q.dir * d);
                return Some((d, a));
            }
            acc += w[k];
        }
        None
    }
}

/// Φ(x) da normal padrão (erfc de Abramowitz & Stegun 7.1.26 via a aproximação de Zelen &
/// Severo; erro < 7.5e-8).
fn norm_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.231_641_9 * x.abs());
    let poly = t * (0.319_381_530 + t * (-0.356_563_782 + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let q = (-0.5 * x * x).exp() * 0.398_942_280_401_432_7 * poly;
    if x >= 0.0 { 1.0 - q } else { q }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_cdf() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-7);
        assert!((norm_cdf(1.0) - 0.841_344_746).abs() < 1e-6);
        assert!((norm_cdf(-2.0) - 0.022_750_132).abs() < 1e-6);
    }

    #[test]
    fn sun_av_matches_direct_integral() {
        let t = std::time::Instant::now();
        sun_extinction();
        eprintln!("tabela: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        for (l, b, d) in [(0.0f64, 0.0f64, 2000.0), (90.0, 2.0, 800.0), (200.0, -5.0, 3000.0), (30.0, 40.0, 500.0), (300.0, 0.5, 150.0)] {
            let (l, b) = (l.to_radians(), b.to_radians());
            let pos = SUN_POS + DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin()) * d;
            let (t, r) = (sun_av(pos), model::extinction_av(SUN_POS, pos));
            // a tabela é bilinear em células de ~2.8°: a diferença vem da variação angular da poeira
            assert!((t - r).abs() < 0.15 + 0.25 * r, "l={l} b={b} d={d}: tabela {t:.3} direto {r:.3}");
        }
        assert_eq!(sun_av(SUN_POS), 0.0);
    }
}
