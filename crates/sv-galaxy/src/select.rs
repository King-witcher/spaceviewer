//! Seleção dos chunks visíveis para uma câmera e uma magnitude limite.
//!
//! Cada banda de luminosidade b tem um raio de visibilidade d_vis(b) = distância em que a estrela
//! mais brilhante da banda atinge `m_lim`, e é pedida num nível espacial cujo nó mede no máximo
//! d_vis / `chunks_per_radius`. O nível depende só de `m_lim`, não da câmera: a seleção é estável
//! enquanto a exposição não muda, e o número de chunks por banda é limitado (~(2·cpr + 2)³ no
//! pior caso, tipicamente uma esfera de raio cpr + 1 chunks).

use glam::DVec3;
use sv_core::octree::{band_bright_mag, NodeKey, ROOT_HALF};
use sv_core::photometry::distance_for_apparent_mag;

use crate::generate::{State, TBox, MAX_SPATIAL_LEVEL, NO_LEAF};
use crate::grid::node_size;
use crate::model::N_POP;
use crate::{ChunkKey, Galaxy, N_BANDS};

/// Resultado de [`Galaxy::select_chunks`].
#[derive(Clone, Debug, Default)]
pub struct Selection {
    /// Chunks a carregar, ordenados por (banda, nó). Só chunks com estrelas.
    pub chunks: Vec<ChunkKey>,
    /// Nível espacial em que cada banda foi pedida (função só de `m_lim_eff`).
    pub band_levels: [u8; N_BANDS],
    /// Magnitude limite efetiva (≤ `m_lim` pedido; menor se o orçamento estourou).
    pub m_lim_eff: f64,
    /// Soma das contagens dos chunks listados (procedurais antes do filtro de completeza + catálogo).
    pub expected_stars: f64,
}

/// Raio de visibilidade da banda para a magnitude limite.
#[inline]
fn band_radius(band: usize, m_lim: f64) -> f64 {
    distance_for_apparent_mag(band_bright_mag(band as u8), m_lim)
}

/// Nível espacial de cada banda: o menor nível cujo nó (lado) mede ≤ d_vis / `chunks_per_radius`.
pub fn band_spatial_levels(m_lim: f64, chunks_per_radius: f64) -> [u8; N_BANDS] {
    let cpr = if chunks_per_radius > 0.0 { chunks_per_radius } else { 3.0 };
    std::array::from_fn(|b| {
        let want = band_radius(b, m_lim) / cpr;
        let l = (2.0 * ROOT_HALF / want).log2().ceil();
        if l.is_nan() { 0 } else { l.clamp(0.0, MAX_SPATIAL_LEVEL as f64) as u8 }
    })
}

struct Ctx<'a> {
    g: &'a Galaxy,
    band: usize,
    level: u8,
    d2: f64,
    cam: DVec3,
    total: f64,
    out: Option<&'a mut Vec<ChunkKey>>,
    stars: Vec<sv_core::Star>,
    keys: Vec<NodeKey>,
    /// Pilha de posições (coordenadas t) das estrelas avulsas — as de folhas de ancestrais — que
    /// caem no nó em visita: cada nó enxerga a sua fatia no topo.
    pts: Vec<DVec3>,
}

impl Ctx<'_> {
    #[inline]
    fn emit(&mut self, key: NodeKey, count: u64) {
        self.total += count as f64;
        if let Some(out) = self.out.as_deref_mut() {
            out.push(ChunkKey { band: self.band as u8, node: key });
        }
    }

    /// `self.pts[start..]`: estrelas avulsas dentro deste nó.
    fn visit(&mut self, key: NodeKey, st: &State, start: usize) {
        let tb = TBox::of(key);
        if !(tb.dist2(self.cam) < self.d2) {
            return;
        }
        if key.level == self.level {
            let own = |p: usize| st.leaf[p] == NO_LEAF || st.leaf[p] == key.level;
            let mut count = (self.pts.len() - start) as u64 + (0..N_POP).filter(|&p| own(p)).map(|p| st.n[p]).sum::<u64>();
            self.g.catalog_for_each(ChunkKey { band: self.band as u8, node: key }, |_| count += 1);
            if count > 0 {
                self.emit(key, count);
            }
            return;
        }
        // populações que viram folha neste nó: gera as posições das suas estrelas
        for p in 0..N_POP {
            if st.leaf[p] == key.level && st.n[p] > 0 {
                self.stars.clear();
                self.g.gen_leaf(self.band, p, key, st.n[p], None, false, &mut self.stars);
                self.pts.extend(self.stars.iter().map(|s| s.pos + DVec3::splat(ROOT_HALF)));
            }
        }
        let end = self.pts.len();
        if !st.live() {
            // Só restam estrelas avulsas (e catálogo): vai direto aos nós do nível da banda.
            let inv = 1.0 / node_size(self.level);
            let level = self.level;
            let to_key = |t: DVec3| NodeKey { level, x: (t.x * inv) as u32, y: (t.y * inv) as u32, z: (t.z * inv) as u32 };
            self.keys.clear();
            self.keys.extend(self.pts[start..end].iter().map(|t| to_key(*t)));
            for e in self.g.catalog_range(self.band, key) {
                let t = e.star.pos + DVec3::splat(ROOT_HALF);
                if tb.contains(t) {
                    self.keys.push(to_key(t));
                }
            }
            self.keys.sort_unstable();
            let mut i = 0;
            while i < self.keys.len() {
                let k = self.keys[i];
                let mut j = i + 1;
                while j < self.keys.len() && self.keys[j] == k {
                    j += 1;
                }
                if TBox::of(k).dist2(self.cam) < self.d2 {
                    self.emit(k, (j - i) as u64);
                }
                i = j;
            }
            return;
        }
        let cs = self.g.split(self.band, key, st, true);
        let ch = key.children();
        for i in 0..8 {
            let cb = TBox::of(ch[i]);
            for j in start..end {
                let t = self.pts[j];
                if cb.contains(t) {
                    self.pts.push(t);
                }
            }
            self.visit(ch[i], &cs[i], end);
            self.pts.truncate(end);
        }
    }
}

impl Galaxy {
    /// Seleção para um `m_lim` fixo: soma das contagens e níveis das bandas; lista os chunks em
    /// `out` se pedido.
    fn select_at(&self, camera: DVec3, m_lim: f64, cpr: f64, out: Option<&mut Vec<ChunkKey>>) -> (f64, [u8; N_BANDS]) {
        let levels = band_spatial_levels(m_lim, cpr);
        let mut ctx = Ctx { g: self, band: 0, level: 0, d2: 0.0, cam: camera + DVec3::splat(ROOT_HALF), total: 0.0, out, stars: Vec::new(), keys: Vec::new(), pts: Vec::with_capacity(256) };
        for band in 0..N_BANDS {
            let root = self.roots[band];
            if root.empty() && self.catalog_range(band, NodeKey::ROOT).is_empty() {
                continue;
            }
            let d = band_radius(band, m_lim);
            ctx.band = band;
            ctx.level = levels[band];
            ctx.d2 = d * d;
            ctx.pts.clear();
            ctx.visit(NodeKey::ROOT, &root, 0);
        }
        (ctx.total, levels)
    }

    /// Chunks visíveis da câmera até a magnitude limite `m_lim`.
    ///
    /// Para cada banda b: d_vis = `distance_for_apparent_mag(band_bright_mag(b), m_lim)`; a banda
    /// é pedida no menor nível espacial cujo nó mede ≤ d_vis / `chunks_per_radius` (limitado a
    /// 0..=[`MAX_SPATIAL_LEVEL`]) e entram os nós desse nível cuja caixa está a menos de d_vis da
    /// câmera e que têm alguma estrela (procedural ou de catálogo). Se a soma das contagens
    /// passar de `max_stars`, `m_lim` é reduzido (falsa posição; para quando a seleção usa ≥ 97% do
    /// orçamento ou o intervalo fica < 0.01 mag) e a seleção devolvida é a de `m_lim_eff`.
    pub fn select_chunks(&self, camera: DVec3, m_lim: f64, max_stars: f64, chunks_per_radius: f64) -> Selection {
        let cpr = if chunks_per_radius > 0.0 { chunks_per_radius } else { 3.0 };
        let mut chunks = Vec::with_capacity(4096);
        let (total, levels) = self.select_at(camera, m_lim, cpr, Some(&mut chunks));
        if total <= max_stars {
            chunks.sort_unstable();
            return Selection { chunks, band_levels: levels, m_lim_eff: m_lim, expected_stars: total };
        }
        // Orçamento estourado: acha por bisseção o maior m_lim que cabe.
        let mut hi = m_lim;
        let mut lo = m_lim;
        let mut step = (0.4 * (total / max_stars.max(1.0)).log10() / 0.5).clamp(0.25, 8.0);
        let mut fits = false;
        let (mut lo_total, mut hi_total) = (0.0, total);
        for _ in 0..12 {
            lo -= step;
            lo_total = self.select_at(camera, lo, cpr, None).0;
            if lo_total <= max_stars {
                fits = true;
                break;
            }
            hi = lo;
            hi_total = lo_total;
            step *= 2.0;
        }
        if fits {
            // falsa posição em ln(contagem), com passo mínimo de 15% do intervalo
            let target = max_stars.max(1.0).ln();
            let (mut f_lo, mut f_hi) = (lo_total.max(1.0).ln(), hi_total.max(1.0).ln());
            for _ in 0..16 {
                if hi - lo <= 0.01 || lo_total >= 0.97 * max_stars {
                    break;
                }
                let t = if f_hi > f_lo { ((target - f_lo) / (f_hi - f_lo)).clamp(0.15, 0.85) } else { 0.5 };
                let mid = lo + (hi - lo) * t;
                let n = self.select_at(camera, mid, cpr, None).0;
                if n <= max_stars {
                    (lo, lo_total, f_lo) = (mid, n, n.max(1.0).ln());
                } else {
                    (hi, f_hi) = (mid, n.max(1.0).ln());
                }
            }
        }
        chunks.clear();
        let (total, levels) = self.select_at(camera, lo, cpr, Some(&mut chunks));
        chunks.sort_unstable();
        Selection { chunks, band_levels: levels, m_lim_eff: lo, expected_stars: total }
    }
}
