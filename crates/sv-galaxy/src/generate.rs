//! Geração determinística das estrelas de um chunk = (banda de luminosidade, nó em qualquer nível).
//!
//! Para cada (banda, população) existe UMA árvore de contagens sobre a octree espacial:
//! * raiz: N ~ Poisson(λ total da população na banda);
//! * a contagem de um nó é repartida entre os 8 filhos por multinomial (binomiais sequenciais
//!   exatas) com pesos ∫ρ dV de cada filho, semeada por (banda, população, chave do pai) — logo
//!   as contagens de regiões disjuntas são Poissons independentes, como numa geração direta;
//! * FOLHA = nó com contagem ≤ [`LEAF_MAX`]: critério só de contagem, independente de quem pede.
//!   As estrelas da folha (luminosidade pela função quantil da banda, atributos, posição segundo
//!   a densidade dentro da caixa) saem de um PRNG semeado por (banda, população, chave da folha).
//!
//! Um pedido de chunk caminha da raiz até o nó (repartições dos níveis de cima em cache por
//! thread); se uma população já virou folha acima do nó, gera a folha e recorta pela caixa; senão
//! desce gerando todas as folhas abaixo. Assim o conjunto de estrelas de uma região é o mesmo, bit
//! a bit, seja qual for o nível espacial em que é pedido.
//!
//! As árvores dependem só do modelo (constante), não da instância de [`Galaxy`] nem do catálogo.

use std::cell::RefCell;

use glam::DVec3;
use sv_core::frame::SUN_POS;
use sv_core::octree::{splitmix64, NodeKey, ROOT_HALF};
use sv_core::Star;

use crate::grid::{node_size, z_range, Grid, CELL, CELL_LEVEL};
use crate::model::{DISK_HZ, N_DISK, N_POP, POP_BULGE, POP_HALO, POP_THIN_YOUNG};
use crate::popsyn::{PopTables, NQ, TEFF_SCATTER_DEX};
use crate::rng::{binomial, poisson, Rng};
use crate::{ChunkKey, Galaxy, N_BANDS};

/// Contagem máxima de uma folha da árvore de contagens (por banda × população).
pub const LEAF_MAX: u64 = 16;
/// Nível espacial máximo de um chunk (lado do nó ≈ 1e-3 pc). Nesse nível todo nó é folha.
pub const MAX_SPATIAL_LEVEL: u8 = 26;
pub(crate) const NO_LEAF: u8 = u8::MAX;

// ------------------------------------------------------------------ agrupamento hierárquico

/// Estrelas jovens nascem agrupadas de forma hierárquica — complexos de ~0.5 kpc, associações
/// OB de dezenas de pc, aglomerados de ~1 pc — e o agrupamento se desfaz com a idade
/// (Efremov & Elmegreen 1998; Gieles et al. 2008; Gouliermis 2018). Modelo: a população do disco
/// fino jovem tem a densidade suave multiplicada por uma cascata log-normal conservativa —
/// em cada repartição de um nó de nível [`CLUSTER_TOP_LEVEL`] ou mais fundo, o peso de cada
/// filho é multiplicado por exp(σ·g), g ~ N(0, 1) sorteado pela chave do filho (o mesmo campo
/// para todas as bandas, então estrelas de todas as massas nascem nos mesmos lugares). A
/// contagem do pai é conservada; o resultado é um fractal com dimensão de correlação
/// ≈ 3 − σ²/ln 2 ≈ 2.3 para σ = 0.7, a observada em regiões de formação estelar.
pub const CLUSTER_SIGMA: f64 = 0.7;
/// Nível do pai mais raso modulado (nó de 1 kpc: filhos de 512 pc).
pub const CLUSTER_TOP_LEVEL: u8 = 6;
/// Filhos mais finos modulados: nível 16 (1 pc, aglomerados).
pub const CLUSTER_MAX_LEVEL: u8 = 16;
/// Dispersão: uma estrela de idade t se afastou ~v·t do lugar onde nasceu (v ≈ 1 km/s ≈
/// 1 pc/Myr, a dispersão de velocidades interna de aglomerados e associações), apagando a
/// estrutura menor que isso. A banda usa a idade mediana das suas estrelas jovens.
pub const CLUSTER_DISPERSAL_PC_PER_MYR: f64 = 1.0;

/// Fator da cascata do nó `k` (log-normal de mediana 1).
#[inline]
pub(crate) fn cascade_w(k: NodeKey) -> f64 {
    let h = splitmix64(k.seed() ^ 0xC1A5_7E25_0F57_A125);
    let u1 = ((h >> 40) as f64 + 0.5) * (1.0 / 16_777_216.0);
    let u2 = (h & 0xFF_FFFF) as f64 * (1.0 / 16_777_216.0);
    let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
    (CLUSTER_SIGMA * g).exp()
}

/// Por banda: nível mais fundo cujos nós ainda são modulados pela cascata (0 = nenhum). É o
/// maior nível com lado ≥ 1 pc + v·idade, limitado a [`CLUSTER_MAX_LEVEL`].
pub(crate) fn cluster_levels(pops: &[PopTables]) -> [u8; N_BANDS] {
    let ages = &pops[POP_THIN_YOUNG].band_age;
    std::array::from_fn(|b| {
        let age_myr = ages[b] * 1e3;
        if !(age_myr >= 0.0) {
            return 0;
        }
        let r = 1.0 + CLUSTER_DISPERSAL_PC_PER_MYR * age_myr;
        let l = (2.0 * ROOT_HALF / r).log2().floor().min(CLUSTER_MAX_LEVEL as f64);
        if l > CLUSTER_TOP_LEVEL as f64 { l as u8 } else { 0 }
    })
}

/// Nível da grade de repartições guardadas no cache por thread.
const CACHE_MAX_LEVEL: u8 = 14;
const CACHE_SIZE: usize = 1 << 12;
/// Acima deste nº de estrelas, o rascunho do thread é liberado ao final do chunk.
const SCRATCH_KEEP: usize = 1 << 18;

/// Dispersão intrínseca de Teff (fração, = ln 10 × dex) por tipo de estrela.
const TEFF_SCATTER_LN: [f64; 6] = {
    let mut t = [0.0; 6];
    let mut i = 0;
    while i < 6 {
        t[i] = TEFF_SCATTER_DEX[i] * std::f64::consts::LN_10;
        i += 1;
    }
    t
};

/// Estado das árvores de contagens de uma banda num nó. Para cada população: se
/// `leaf[p] == NO_LEAF`, `n[p]` (> LEAF_MAX) é a contagem do próprio nó e a árvore continua
/// abaixo; senão a população virou folha no ancestral (ou no próprio nó) de nível `leaf[p]`, e
/// `n[p]` é a contagem DESSA folha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct State {
    pub n: [u64; N_POP],
    pub leaf: [u8; N_POP],
}

impl State {
    /// Alguma população ainda tem árvore abaixo deste nó.
    #[inline(always)]
    pub fn live(&self) -> bool {
        self.leaf.iter().any(|l| *l == NO_LEAF)
    }
    #[inline(always)]
    pub fn empty(&self) -> bool {
        self.n.iter().all(|n| *n == 0)
    }
}

#[inline(always)]
fn leaf_mark(n: u64, level: u8) -> u8 {
    if n <= LEAF_MAX || level >= MAX_SPATIAL_LEVEL { level } else { NO_LEAF }
}

/// Identificador do fluxo de PRNG: tipo (1 raiz, 2 repartição, 3 folha), banda, população.
#[inline(always)]
fn sid(band: usize, p: usize, kind: u64) -> u64 {
    kind << 16 | (band as u64) << 8 | p as u64
}

pub(crate) fn root_states(grid: &Grid, pops: &[PopTables]) -> [State; N_BANDS] {
    let total = grid.node_integrals(NodeKey::ROOT);
    std::array::from_fn(|band| {
        let mut st = State { n: [0; N_POP], leaf: [0; N_POP] };
        for p in 0..N_POP {
            let mut rng = Rng::stream(NodeKey::ROOT.seed(), sid(band, p, 1));
            st.n[p] = poisson(total[p] * pops[p].frac[band], &mut rng);
            st.leaf[p] = leaf_mark(st.n[p], 0);
        }
        st
    })
}

struct SplitCache {
    tags: Vec<(NodeKey, u8)>,
    vals: Vec<[[u64; N_POP]; 8]>,
}

impl SplitCache {
    fn new() -> SplitCache {
        SplitCache { tags: vec![(NodeKey::ROOT, u8::MAX); CACHE_SIZE], vals: vec![[[0; N_POP]; 8]; CACHE_SIZE] }
    }
    /// Contagens dos filhos de `parent` (mapeamento direto; calcula e guarda se faltar).
    #[inline]
    fn get(&mut self, g: &Galaxy, band: usize, parent: NodeKey, st: &State) -> &[[u64; N_POP]; 8] {
        let i = splitmix64(parent.seed() ^ (band as u64).wrapping_mul(0xA24B_AED4_963E_E407)) as usize & (CACHE_SIZE - 1);
        if self.tags[i] != (parent, band as u8) {
            self.vals[i] = g.child_counts(band, parent, st);
            self.tags[i] = (parent, band as u8);
        }
        &self.vals[i]
    }
}

#[derive(Default)]
struct Scratch {
    buf: Vec<Star>,
    idx: Vec<u32>,
}

thread_local! {
    static SPLITS: RefCell<Option<SplitCache>> = const { RefCell::new(None) };
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Caixa semiaberta [lo, hi) em coordenadas t = posição + ROOT_HALF (exatas em f64 para os
/// cantos dos nós de qualquer nível).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TBox {
    pub lo: DVec3,
    pub hi: DVec3,
}

impl TBox {
    #[inline(always)]
    pub fn of(key: NodeKey) -> TBox {
        let s = node_size(key.level);
        let lo = DVec3::new(key.x as f64, key.y as f64, key.z as f64) * s;
        TBox { lo, hi: lo + DVec3::splat(s) }
    }
    #[inline(always)]
    pub fn contains(&self, t: DVec3) -> bool {
        t.cmpge(self.lo).all() && t.cmplt(self.hi).all()
    }
    /// Distância² de `t` à caixa.
    #[inline(always)]
    pub fn dist2(&self, t: DVec3) -> f64 {
        (self.lo - t).max(t - self.hi).max(DVec3::ZERO).length_squared()
    }
}

impl Galaxy {
    /// Contagens dos 8 filhos de `parent` para as populações ainda vivas em `st`.
    fn child_counts(&self, band: usize, parent: NodeKey, st: &State) -> [[u64; N_POP]; 8] {
        let live = |p: usize| st.leaf[p] == NO_LEAF;
        let mut w = self.grid.child_integrals(parent, (0..N_DISK).any(live), live(POP_BULGE), live(POP_HALO));
        if live(POP_THIN_YOUNG) && st.n[POP_THIN_YOUNG] > 0 && parent.level >= CLUSTER_TOP_LEVEL && parent.level < self.cluster_cut[band] {
            let ch = parent.children();
            for i in 0..8 {
                w[i][POP_THIN_YOUNG] *= cascade_w(ch[i]);
            }
        }
        let mut out = [[0u64; N_POP]; 8];
        for p in 0..N_POP {
            if st.leaf[p] != NO_LEAF {
                continue;
            }
            // soma dos pesos restantes (de trás para frente: exata quando os últimos são zero)
            let mut suffix = [0.0f64; 9];
            for i in (0..8).rev() {
                suffix[i] = suffix[i + 1] + w[i][p].max(0.0);
            }
            let uniform = !(suffix[0] > 0.0);
            let mut rng = Rng::stream(parent.seed(), sid(band, p, 2));
            let mut rem = st.n[p];
            for i in 0..7 {
                if rem == 0 {
                    break;
                }
                let pr = if uniform { 1.0 / (8 - i) as f64 } else { w[i][p].max(0.0) / suffix[i] };
                let k = binomial(rem, pr, &mut rng);
                out[i][p] = k;
                rem -= k;
            }
            out[7][p] = rem;
        }
        out
    }

    /// Razão entre a intensidade das jovens da banda no nó com a cascata do agrupamento e sem ela
    /// (1 fora dos níveis modulados). O(nível).
    pub(crate) fn cascade_factor(&self, band: usize, key: NodeKey) -> f64 {
        let cut = self.cluster_cut[band].min(key.level);
        let mut f = 1.0;
        for l in CLUSTER_TOP_LEVEL..cut {
            let parent = ancestor(key, l);
            let child = ancestor(key, l + 1);
            let ci = self.grid.child_integrals(parent, true, false, false);
            let ch = parent.children();
            let (mut sw, mut s0, mut wc, mut w0) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..8 {
                let w = ci[i][POP_THIN_YOUNG].max(0.0);
                let c = cascade_w(ch[i]);
                sw += w * c;
                s0 += w;
                if ch[i] == child {
                    (wc, w0) = (w * c, w);
                }
            }
            if !(w0 > 0.0 && sw > 0.0) {
                return if w0 > 0.0 { 1.0 } else { 0.0 };
            }
            f *= (wc / sw) / (w0 / s0);
        }
        f
    }

    /// Estados dos 8 filhos de `parent` (na ordem de `NodeKey::children`).
    pub(crate) fn split(&self, band: usize, parent: NodeKey, st: &State, cached: bool) -> [State; 8] {
        let mut out = [*st; 8];
        if !st.live() {
            return out;
        }
        let counts = if cached && parent.level <= CACHE_MAX_LEVEL {
            SPLITS.with(|cell| *cell.borrow_mut().get_or_insert_with(SplitCache::new).get(self, band, parent, st))
        } else {
            self.child_counts(band, parent, st)
        };
        let level = parent.level + 1;
        for p in 0..N_POP {
            if st.leaf[p] == NO_LEAF {
                for i in 0..8 {
                    out[i].n[p] = counts[i][p];
                    out[i].leaf[p] = leaf_mark(counts[i][p], level);
                }
            }
        }
        out
    }

    /// Estado da banda no nó `key`: caminha da raiz seguindo as contagens.
    pub(crate) fn walk(&self, band: usize, key: NodeKey) -> State {
        let mut st = self.roots[band];
        if key.level == 0 || !st.live() {
            return st;
        }
        SPLITS.with(|cell| {
            let mut guard = cell.borrow_mut();
            let c = guard.get_or_insert_with(SplitCache::new);
            for l in 0..key.level {
                if !st.live() {
                    break;
                }
                let sh = key.level - l;
                let parent = NodeKey { level: l, x: key.x >> sh, y: key.y >> sh, z: key.z >> sh };
                let b = sh - 1;
                let i = (((key.x >> b) & 1) | ((key.y >> b) & 1) << 1 | ((key.z >> b) & 1) << 2) as usize;
                let counts = if l <= CACHE_MAX_LEVEL { c.get(self, band, parent, &st)[i] } else { self.child_counts(band, parent, &st)[i] };
                for p in 0..N_POP {
                    if st.leaf[p] == NO_LEAF {
                        st.n[p] = counts[p];
                        st.leaf[p] = leaf_mark(counts[p], l + 1);
                    }
                }
            }
        });
        st
    }

    /// Gera as `n` estrelas da folha (banda, população, nó) e acrescenta a `out` as que caem em
    /// `clip` (todas se `None`) e sobrevivem ao filtro de completeza do catálogo (se `use_filter`).
    pub(crate) fn gen_leaf(&self, band: usize, p: usize, leaf: NodeKey, n: u64, clip: Option<&TBox>, use_filter: bool, out: &mut Vec<Star>) {
        let tab = &self.pops[p].bands[band];
        if tab.is_empty() || n == 0 {
            return;
        }
        let grid = &self.grid;
        let mut rng = Rng::stream(leaf.seed(), sid(band, p, 3));
        let size = node_size(leaf.level);
        let lo = DVec3::new(leaf.x as f64, leaf.y as f64, leaf.z as f64) * size;
        // maior t ainda dentro da caixa semiaberta
        let hi = DVec3::new((lo.x + size).next_down(), (lo.y + size).next_down(), (lo.z + size).next_down());
        let root = DVec3::splat(ROOT_HALF);
        // filtro de completeza: só nas folhas que podem ter alguma estrela afinável
        let filter = self.filter.as_ref().filter(|f| {
            use_filter && f.may_drop(tab.q[0] as f64, TBox { lo, hi: lo + DVec3::splat(size) }.dist2(SUN_POS + root).sqrt())
        });
        // jovens agrupadas: as n estrelas descem a cascata de uma vez (multinomial por nível) até
        // os nós do nível `cut`; cada nó alcançado ganha seu amostrador da densidade suave
        let cut = if p == POP_THIN_YOUNG { self.cluster_cut[band] } else { 0 };
        let mut cells = Vec::new();
        if leaf.level < cut {
            self.cascade_cells(leaf, p, n, cut, &mut Rng::stream(leaf.seed(), sid(band, p, 4)), &mut cells);
        }
        let (mut next, mut left) = (0usize, if cells.is_empty() { u64::MAX } else { 0 });
        let mut cur = (leaf, lo, size);
        let mut sampler = PosSampler::new(grid, leaf, p, lo, size);
        let q = &tab.q[..NQ + 1];
        let attr = &tab.attr[..];
        let na = attr.len() as i64;
        let win = tab.window as i64;
        for _ in 0..n {
            // luminosidade: função quantil da banda no ponto u da CDF
            let u = rng.f64();
            let xq = u * NQ as f64;
            let i = xq as usize;
            let (a, b) = (q[i] as f64, q[i + 1] as f64);
            let lum = (a + (b - a) * (xq - i as f64)) as f32;
            // atributos: modelo na janela ±win em torno de u (reflexão nas bordas) + dispersão de Teff
            let x = rng.next();
            let off = ((((x >> 48) as i64) * (2 * win + 1)) >> 16) - win;
            let mut j = (u * na as f64) as i64 + off;
            if j < 0 {
                j = -j - 1;
            }
            if j >= na {
                j = 2 * na - 1 - j;
            }
            let at = attr[j.clamp(0, na - 1) as usize];
            let z = ((x & 0xFFFF) + ((x >> 16) & 0xFFFF) + ((x >> 32) & 0xFFFF)) as f64 * (2.0 / 65536.0) - 3.0;
            let dt = TEFF_SCATTER_LN[at.kind as usize] * z;
            while left == 0 {
                let (k, c) = cells[next];
                next += 1;
                left = c;
                let s = node_size(k.level);
                cur = (k, DVec3::new(k.x as f64, k.y as f64, k.z as f64) * s, s);
                sampler = PosSampler::new(grid, k, p, cur.1, s);
            }
            left -= 1;
            let t = sampler.sample(grid, cur.0, p, cur.1, cur.2, &mut rng).clamp(lo, hi);
            if let Some(b) = clip {
                if !b.contains(t) {
                    continue;
                }
            }
            let pos = t - root;
            if let Some(f) = filter {
                if !f.keep(lum as f64, pos) {
                    continue;
                }
            }
            out.push(Star { pos, lum_v: lum, teff: (at.teff as f64 * (1.0 + dt)) as f32, radius_rsun: (at.radius as f64 * (1.0 - 2.0 * dt)) as f32, kind: at.kind, catalog_index: Star::PROCEDURAL });
        }
    }

    /// Distribui as `n` jovens do nó `k` pelos seus descendentes do nível `cut` (cadeia de binomiais
    /// com pesos = integrais × fator da cascata, como em `child_counts`), acrescentando a `out` os
    /// nós alcançados com suas contagens (soma = n).
    fn cascade_cells(&self, k: NodeKey, p: usize, n: u64, cut: u8, rng: &mut Rng, out: &mut Vec<(NodeKey, u64)>) {
        if n == 0 {
            return;
        }
        if k.level >= cut {
            out.push((k, n));
            return;
        }
        let ci = self.grid.child_integrals(k, true, false, false);
        let ch = k.children();
        let w: [f64; 8] = std::array::from_fn(|i| ci[i][p].max(0.0) * if k.level >= CLUSTER_TOP_LEVEL { cascade_w(ch[i]) } else { 1.0 });
        let mut suffix = [0.0f64; 9];
        for i in (0..8).rev() {
            suffix[i] = suffix[i + 1] + w[i];
        }
        let uniform = !(suffix[0] > 0.0);
        let mut rem = n;
        for i in 0..8 {
            if rem == 0 {
                break;
            }
            let c = if i == 7 { rem } else { binomial(rem, if uniform { 1.0 / (8 - i) as f64 } else { w[i] / suffix[i] }, rng) };
            rem -= c;
            self.cascade_cells(ch[i], p, c, cut, rng, out);
        }
    }

    /// Gera todas as folhas abaixo de `key` das populações ainda vivas em `st`.
    fn descend(&self, band: usize, key: NodeKey, st: &State, out: &mut Vec<Star>) {
        let ch = key.children();
        let cs = self.split(band, key, st, false);
        for i in 0..8 {
            let c = &cs[i];
            for p in 0..N_POP {
                if st.leaf[p] == NO_LEAF && c.leaf[p] != NO_LEAF && c.n[p] > 0 {
                    self.gen_leaf(band, p, ch[i], c.n[p], None, true, out);
                }
            }
            if c.live() {
                self.descend(band, ch[i], c, out);
            }
        }
    }
}

#[inline(always)]
fn valid(ck: ChunkKey) -> bool {
    let k = ck.node;
    (ck.band as usize) < N_BANDS && k.level <= MAX_SPATIAL_LEVEL && (k.x | k.y | k.z) >> k.level == 0
}

#[inline(always)]
fn ancestor(key: NodeKey, level: u8) -> NodeKey {
    let sh = key.level - level;
    NodeKey { level, x: key.x >> sh, y: key.y >> sh, z: key.z >> sh }
}

pub(crate) fn generate(g: &Galaxy, ck: ChunkKey) -> Vec<Star> {
    if !valid(ck) {
        return Vec::new();
    }
    let (band, key) = (ck.band as usize, ck.node);
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let sc = &mut *guard;
        sc.buf.clear();
        // catálogo primeiro: a ordenação é estável, então em empate ele fica na frente
        g.catalog_for_each(ck, |s| sc.buf.push(*s));
        let st = g.walk(band, key);
        let tb = TBox::of(key);
        for p in 0..N_POP {
            if st.n[p] == 0 || st.leaf[p] == NO_LEAF {
                continue;
            }
            let leaf = ancestor(key, st.leaf[p]);
            g.gen_leaf(band, p, leaf, st.n[p], (leaf.level < key.level).then_some(&tb), true, &mut sc.buf);
        }
        if st.live() {
            let n: u64 = (0..N_POP).filter(|&p| st.leaf[p] == NO_LEAF).map(|p| st.n[p]).sum();
            sc.buf.reserve(n as usize);
            g.descend(band, key, &st, &mut sc.buf);
        }
        let out = sorted_by_lum(&sc.buf, &mut sc.idx);
        if sc.buf.capacity() > SCRATCH_KEEP {
            *sc = Scratch::default();
        }
        out
    })
}

pub(crate) fn count(g: &Galaxy, ck: ChunkKey) -> u64 {
    if !valid(ck) {
        return 0;
    }
    let (band, key) = (ck.band as usize, ck.node);
    let mut total = 0u64;
    g.catalog_for_each(ck, |_| total += 1);
    let st = g.walk(band, key);
    let tb = TBox::of(key);
    for p in 0..N_POP {
        if st.n[p] == 0 {
            continue;
        }
        if st.leaf[p] == NO_LEAF || st.leaf[p] == key.level {
            total += st.n[p];
        } else {
            // folha acima do nó: conta as estrelas da folha que caem na caixa
            SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.buf.clear();
                g.gen_leaf(band, p, ancestor(key, st.leaf[p]), st.n[p], Some(&tb), false, &mut sc.buf);
                total += sc.buf.len() as u64;
            });
        }
    }
    total
}

/// Cópia de `buf` ordenada por `lum_v` decrescente, estável: distribuição em baldes pelos bits do
/// f32 (≈ uniformes em log L dentro da banda) + inserção local. O(N).
fn sorted_by_lum(buf: &[Star], idx: &mut Vec<u32>) -> Vec<Star> {
    let n = buf.len();
    let mut out: Vec<Star>;
    let (mut lo, mut hi) = (u32::MAX, 0u32);
    if n > 48 {
        for s in buf {
            let b = s.lum_v.to_bits();
            lo = lo.min(b);
            hi = hi.max(b);
        }
    }
    if n <= 48 || lo == hi {
        out = buf.to_vec();
    } else {
        let scale = n as f64 / (hi - lo) as f64 * (1.0 - 1e-9);
        let bucket = |s: &Star| ((hi - s.lum_v.to_bits()) as f64 * scale) as usize;
        idx.clear();
        idx.resize(n + 1, 0);
        for s in buf {
            idx[bucket(s) + 1] += 1;
        }
        for i in 1..=n {
            idx[i] += idx[i - 1];
        }
        out = vec![Star::default(); n];
        for s in buf {
            let b = bucket(s);
            out[idx[b] as usize] = *s;
            idx[b] += 1;
        }
    }
    for i in 1..n {
        if out[i - 1].lum_v < out[i].lum_v {
            let s = out[i];
            let mut j = i;
            while j > 0 && out[j - 1].lum_v < s.lum_v {
                out[j] = out[j - 1];
                j -= 1;
            }
            out[j] = s;
        }
    }
    out
}

// ------------------------------------------------------------------------------------ posições

/// Densidade ∝ a·(1−t) + b·t em [0,1]: mistura exata de uniforme com triangular (sem sqrt).
#[inline(always)]
fn lin(a: f64, b: f64, u1: f64, u2: f64, us: f64) -> f64 {
    let tri = us * (a + b) < (b - a).abs();
    let m = if b > a { u1.max(u2) } else { u1.min(u2) };
    if tri { m } else { u1 }
}

/// Ponto (x, y) ∈ [0,1)² com densidade bilinear de vértices c = [00, 10, 01, 11].
#[inline(always)]
fn sample_bilinear(c: &[f64; 4], rng: &mut Rng) -> (f64, f64) {
    let (u1, u2) = rng.pair();
    let (u3, u4) = rng.pair();
    let (s1, s2) = rng.pair();
    let x = lin(c[0] + c[2], c[1] + c[3], u1, u2, s1);
    let y = lin(c[0] + (c[1] - c[0]) * x, c[2] + (c[3] - c[2]) * x, u3, u4, s2);
    (x, y)
}

/// Ponto ∈ [0,1)³ com densidade trilinear (vértices na ordem 000, 100, 010, 110, 001, ...).
#[inline(always)]
fn sample_trilinear(v: &[f64; 8], rng: &mut Rng) -> (f64, f64, f64) {
    let (u1, u2) = rng.pair();
    let (u3, u4) = rng.pair();
    let (u5, u6) = rng.pair();
    let (s1, s2) = rng.pair();
    let (s3, _) = rng.pair();
    let x = lin(v[0] + v[2] + v[4] + v[6], v[1] + v[3] + v[5] + v[7], u1, u2, s1);
    let a00 = v[0] + (v[1] - v[0]) * x;
    let a10 = v[2] + (v[3] - v[2]) * x;
    let a01 = v[4] + (v[5] - v[4]) * x;
    let a11 = v[6] + (v[7] - v[6]) * x;
    let y = lin(a00 + a01, a10 + a11, u3, u4, s2);
    let z = lin(a00 + (a10 - a00) * y, a01 + (a11 - a01) * y, u5, u6, s3);
    (x, y, z)
}

/// Índice sorteado com probabilidade ∝ w (uniforme se todos os pesos forem nulos).
#[inline(always)]
fn pick<const N: usize>(w: &[f64; N], u: f64) -> usize {
    let tot: f64 = w.iter().map(|x| x.max(0.0)).sum();
    if !(tot > 0.0) {
        return ((u * N as f64) as usize).min(N - 1);
    }
    let mut x = u * tot;
    let mut last = 0;
    for (i, wi) in w.iter().enumerate() {
        let wi = wi.max(0.0);
        if wi > 0.0 {
            if x < wi {
                return i;
            }
            x -= wi;
            last = i;
        }
    }
    last
}

/// Coordenada z de uma população de disco dentro da faixa vertical do nó (CDF inversa da
/// exponencial truncada).
#[derive(Clone, Copy)]
struct ZSampler {
    z_near: f64,
    sign: f64,
    h: f64,
    q: f64,
}

impl ZSampler {
    fn new(grid: &Grid, key: NodeKey, p: usize) -> ZSampler {
        let zr = z_range(key);
        let q = if key.level == 0 { -(-ROOT_HALF / DISK_HZ[p]).exp_m1() } else { grid.zq[key.level as usize][p] };
        ZSampler { z_near: zr.z_near, sign: zr.sign, h: DISK_HZ[p], q }
    }
    #[inline(always)]
    fn sample(&self, rng: &mut Rng) -> f64 {
        let x = rng.next();
        let u = ((x >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0);
        let t = -self.h * (1.0 - u * self.q).ln();
        // raiz (sign = 0): lado sorteado pelo bit baixo
        let s = if self.sign == 0.0 { if x & 1 == 0 { 1.0 } else { -1.0 } } else { self.sign };
        self.z_near + s * t
    }
}

/// Valores do interpolante trilinear do bojo nos 8 vértices de um nó de nível ≥ CELL_LEVEL
/// (uniforme fora da malha do bojo).
fn bulge_corners(grid: &Grid, key: NodeKey) -> [f64; 8] {
    match grid.bulge_cell_of(key) {
        Some((c, f, inv)) => {
            let cv = grid.bulge_cell(c[0], c[1], c[2]);
            std::array::from_fn(|i| {
                let (dx, dy, dz) = ((i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64);
                crate::grid::trilinear(&cv, f[0] + dx * inv, f[1] + dy * inv, f[2] + dz * inv)
            })
        }
        None => [1.0; 8],
    }
}

/// O halo é amostrado por rejeição quando a densidade varia no máximo ~8× na caixa.
#[inline(always)]
fn halo_bound(grid: &Grid, lo: DVec3, size: f64, level: u8) -> Option<f64> {
    let (m, d) = Grid::halo_scale(lo - DVec3::splat(ROOT_HALF), size);
    (d <= m || level >= 20).then(|| grid.model.n_halo / (m * m * m))
}

/// Posição (em coordenadas t) de uma estrela da população `p` na caixa da folha, segundo o
/// interpolante da densidade: exata dentro das células da malha; nas folhas maiores que uma
/// célula, descida aleatória ponderada pelas integrais até a célula.
enum PosSampler {
    DiskCell { c: [f64; 4], z: ZSampler },
    DiskTree { z: ZSampler },
    BulgeCell { v: [f64; 8] },
    BulgeTree,
    Halo { rmax: f64 },
    HaloTree,
}

impl PosSampler {
    fn new(grid: &Grid, leaf: NodeKey, p: usize, lo: DVec3, size: f64) -> PosSampler {
        if p < N_DISK {
            let z = ZSampler::new(grid, leaf, p);
            if leaf.level >= CELL_LEVEL {
                PosSampler::DiskCell { c: grid.disk_corners_p(leaf, p), z }
            } else {
                PosSampler::DiskTree { z }
            }
        } else if p == POP_BULGE {
            if leaf.level >= CELL_LEVEL { PosSampler::BulgeCell { v: bulge_corners(grid, leaf) } } else { PosSampler::BulgeTree }
        } else {
            match halo_bound(grid, lo, size, leaf.level) {
                Some(rmax) => PosSampler::Halo { rmax },
                None => PosSampler::HaloTree,
            }
        }
    }

    #[inline(always)]
    fn sample(&self, grid: &Grid, leaf: NodeKey, p: usize, lo: DVec3, size: f64, rng: &mut Rng) -> DVec3 {
        match self {
            PosSampler::DiskCell { c, z } => {
                let (fx, fy) = sample_bilinear(c, rng);
                DVec3::new(lo.x + size * fx, lo.y + size * fy, z.sample(rng) + ROOT_HALF)
            }
            PosSampler::DiskTree { z } => {
                // quadtree em xy pelas integrais de área até a célula da malha
                let (mut x, mut y) = (leaf.x, leaf.y);
                for l in leaf.level..CELL_LEVEL {
                    let (x2, y2) = (x * 2, y * 2);
                    let w = [grid.disk_area_p(l + 1, x2, y2, p), grid.disk_area_p(l + 1, x2 + 1, y2, p), grid.disk_area_p(l + 1, x2, y2 + 1, p), grid.disk_area_p(l + 1, x2 + 1, y2 + 1, p)];
                    let i = pick(&w, rng.f64()) as u32;
                    x = x2 + (i & 1);
                    y = y2 + (i >> 1);
                }
                let (ci, cj) = (x as usize, y as usize);
                let c = [grid.disk_vertex(ci, cj)[p] as f64, grid.disk_vertex(ci + 1, cj)[p] as f64, grid.disk_vertex(ci, cj + 1)[p] as f64, grid.disk_vertex(ci + 1, cj + 1)[p] as f64];
                let (fx, fy) = sample_bilinear(&c, rng);
                DVec3::new((x as f64 + fx) * CELL, (y as f64 + fy) * CELL, z.sample(rng) + ROOT_HALF)
            }
            PosSampler::BulgeCell { v } => {
                let (fx, fy, fz) = sample_trilinear(v, rng);
                DVec3::new(lo.x + size * fx, lo.y + size * fy, lo.z + size * fz)
            }
            PosSampler::BulgeTree => {
                let mut k = leaf;
                while k.level < CELL_LEVEL {
                    let ch = k.children();
                    let w: [f64; 8] = std::array::from_fn(|i| grid.bulge_integral(ch[i]));
                    k = ch[pick(&w, rng.f64())];
                }
                let (fx, fy, fz) = sample_trilinear(&bulge_corners(grid, k), rng);
                DVec3::new((k.x as f64 + fx) * CELL, (k.y as f64 + fy) * CELL, (k.z as f64 + fz) * CELL)
            }
            PosSampler::Halo { rmax } => halo_reject(grid, lo, size, *rmax, rng),
            PosSampler::HaloTree => {
                let mut k = leaf;
                loop {
                    let s = node_size(k.level);
                    let klo = DVec3::new(k.x as f64, k.y as f64, k.z as f64) * s;
                    if let Some(rmax) = halo_bound(grid, klo, s, k.level) {
                        break halo_reject(grid, klo, s, rmax, rng);
                    }
                    let ch = k.children();
                    let w: [f64; 8] = std::array::from_fn(|i| grid.halo_integral(ch[i]));
                    k = ch[pick(&w, rng.f64())];
                }
            }
        }
    }
}

#[inline(always)]
fn halo_reject(grid: &Grid, lo: DVec3, size: f64, rmax: f64, rng: &mut Rng) -> DVec3 {
    loop {
        let (a, b) = rng.pair();
        let (c, d) = rng.pair();
        let t = DVec3::new(lo.x + size * a, lo.y + size * b, lo.z + size * c);
        if d * rmax <= grid.model.halo(t.x - ROOT_HALF, t.y - ROOT_HALF, t.z - ROOT_HALF) {
            break t;
        }
    }
}
