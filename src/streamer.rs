//! Streaming de chunks da galáxia: seleção em thread própria, geração no pool do rayon, upload
//! para o buffer de estrelas do renderer e montagem dos draws do quadro (culling na CPU).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use glam::{DMat3, DVec3};
use sv_core::{GpuStar, NearStar, Star};
use sv_galaxy::{ChunkKey, Galaxy, Selection};
use sv_render::{Renderer, StarDraw, StarRange};

/// Raio near mínimo como fração do meio-lado do chunk: fora dele o erro de posição em f32
/// (≈ half·1.2e-7) fica abaixo de ~0.05 px.
const NEAR_HALF_FRACTION: f64 = 1.0 / 256.0;

/// Lado da célula (pc) em que as camadas filtradas do catálogo são agrupadas em chunks.
const LAYER_CELL_PC: f64 = 64.0;

/// Quais estrelas desenhar individualmente.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StarFilter {
    /// Galáxia completa (catálogo + procedurais).
    All,
    /// Só estrelas do catálogo HYG (todas têm alguma designação: HIP, HD, HR, Gliese…).
    Catalog,
    /// Só estrelas com nome próprio ou designação Bayer/Flamsteed (ex. "Alp CMa").
    Designated,
    /// Só estrelas com nome próprio (ex. "Sirius").
    Named,
}

impl StarFilter {
    pub fn next(self) -> Self {
        match self {
            StarFilter::All => StarFilter::Catalog,
            StarFilter::Catalog => StarFilter::Designated,
            StarFilter::Designated => StarFilter::Named,
            StarFilter::Named => StarFilter::All,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            StarFilter::All => "Todas",
            StarFilter::Catalog => "Catálogo",
            StarFilter::Designated => "Bayer/Flamsteed",
            StarFilter::Named => "Com nome",
        }
    }

    /// Nome usado na linha de comando e no arquivo de configurações.
    pub fn key(self) -> &'static str {
        match self {
            StarFilter::All => "todas",
            StarFilter::Catalog => "catalogo",
            StarFilter::Designated => "bayer",
            StarFilter::Named => "nome",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        Some(match s {
            "todas" | "all" => StarFilter::All,
            "catalogo" | "catálogo" | "catalog" => StarFilter::Catalog,
            "bayer" | "designated" => StarFilter::Designated,
            "nome" | "named" => StarFilter::Named,
            _ => return None,
        })
    }

    fn accepts(self, n: &sv_catalog::StarNames) -> bool {
        match self {
            StarFilter::All | StarFilter::Catalog => true,
            StarFilter::Designated => !n.proper.is_empty() || !n.bf.is_empty(),
            StarFilter::Named => !n.proper.is_empty(),
        }
    }
}

pub struct Chunk {
    pub center: DVec3,
    pub half: f64,
    pub range: StarRange,
    /// Luminosidades como a GPU as vê (código quantizado), decrescentes.
    pub lums: Vec<f32>,
    pub stars: Vec<Star>,
    pub max_radius_pc: f64,
}

struct Generated {
    key: ChunkKey,
    /// `None` = cancelado (não era mais desejado quando o worker pegou).
    data: Option<(Vec<Star>, Vec<GpuStar>)>,
}

struct SelRequest {
    camera: DVec3,
    m_lim: f64,
    max_stars: f64,
    chunks_per_radius: f64,
}

/// Parâmetros do quadro para montar os draws.
pub struct CullParams {
    pub cam_now: DVec3,
    pub cam_open: DVec3,
    /// Rotação mundo→câmera (f64) no fechamento.
    pub view: DMat3,
    pub tan_x: f64,
    pub tan_y: f64,
    pub height_px: f64,
    /// `exposure_scale / 4π`.
    pub k: f64,
    /// Energia em V (sem poeira) abaixo da qual a estrela vai para a luz não resolvida.
    pub e_cut_v: f64,
    pub lut_max: f64,
    pub bright_energy: f64,
    /// Margem extra de frustum em px (rastro do motion blur).
    pub extra_margin_px: f64,
}

#[derive(Default, Clone, Copy)]
pub struct StreamStats {
    pub chunks_loaded: usize,
    pub chunks_pending: usize,
    pub chunks_drawn: usize,
    pub stars_loaded: u64,
    pub stars_submitted: u64,
    pub near_stars: usize,
    pub select_ms: f64,
    pub alloc_failures: u64,
}

#[derive(Clone, Copy)]
pub struct Nearest {
    pub star: Star,
    pub dist: f64,
}

pub struct Streamer {
    galaxy: Arc<Galaxy>,
    chunks: HashMap<ChunkKey, Chunk>,
    pending: HashSet<ChunkKey>,
    desired: HashSet<ChunkKey>,
    desired_shared: Arc<RwLock<HashSet<ChunkKey>>>,
    /// Nível espacial desenhado / desejado por banda.
    active_level: Vec<u8>,
    target_level: Vec<u8>,
    have_selection: bool,
    sel_tx: Sender<SelRequest>,
    sel_rx: Receiver<(Selection, f64)>,
    sel_busy: bool,
    last_req: Option<(DVec3, f64, f64)>,
    gen_tx: Sender<Generated>,
    gen_rx: Receiver<Generated>,
    pub m_lim_eff: f64,
    pub expected_stars: f64,
    pub stats: StreamStats,
    nearest_hint: Option<Star>,
    /// Camadas do catálogo já enviadas à GPU, por filtro (montadas na primeira vez que são pedidas).
    layers: HashMap<StarFilter, Vec<Chunk>>,
    filter: StarFilter,
}

impl Streamer {
    pub fn new(galaxy: Arc<Galaxy>) -> Self {
        let (sel_tx, req_rx) = bounded::<SelRequest>(1);
        let (res_tx, sel_rx) = bounded::<(Selection, f64)>(1);
        let g = galaxy.clone();
        std::thread::Builder::new()
            .name("sv-select".into())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    let t = std::time::Instant::now();
                    let sel = g.select_chunks(req.camera, req.m_lim, req.max_stars, req.chunks_per_radius);
                    if res_tx.send((sel, t.elapsed().as_secs_f64() * 1e3)).is_err() {
                        break;
                    }
                }
            })
            .expect("thread de seleção");
        let (gen_tx, gen_rx) = unbounded();
        Streamer {
            galaxy,
            chunks: HashMap::new(),
            pending: HashSet::new(),
            desired: HashSet::new(),
            desired_shared: Arc::new(RwLock::new(HashSet::new())),
            active_level: Vec::new(),
            target_level: Vec::new(),
            have_selection: false,
            sel_tx,
            sel_rx,
            sel_busy: false,
            last_req: None,
            gen_tx,
            gen_rx,
            m_lim_eff: f64::NEG_INFINITY,
            expected_stars: 0.0,
            stats: StreamStats::default(),
            nearest_hint: None,
            layers: HashMap::new(),
            filter: StarFilter::All,
        }
    }

    pub fn is_settled(&self) -> bool {
        self.have_selection && !self.sel_busy && self.pending.is_empty() && self.active_level == self.target_level
    }

    pub fn filter(&self) -> StarFilter {
        self.filter
    }

    /// Troca o filtro de estrelas. Na primeira vez que um filtro do catálogo é pedido, as estrelas
    /// dele são agrupadas em células de [`LAYER_CELL_PC`] e enviadas à GPU (uma vez só).
    pub fn set_filter(&mut self, renderer: &mut Renderer, catalog: &sv_catalog::Catalog, filter: StarFilter) {
        if filter != StarFilter::All && !self.layers.contains_key(&filter) {
            let mut cells: HashMap<[i64; 3], Vec<Star>> = HashMap::new();
            for (i, (s, n)) in catalog.stars.iter().zip(&catalog.names).enumerate() {
                if filter.accepts(n) {
                    let c = (s.pos / LAYER_CELL_PC).floor().as_i64vec3().to_array();
                    cells.entry(c).or_default().push(Star { catalog_index: i as u32, ..*s });
                }
            }
            let mut layer = Vec::with_capacity(cells.len());
            for (cell, mut stars) in cells {
                let center = (DVec3::new(cell[0] as f64, cell[1] as f64, cell[2] as f64) + 0.5) * LAYER_CELL_PC;
                let mut gpu: Vec<(GpuStar, Star)> = stars.drain(..).map(|s| (s.to_gpu(center), s)).collect();
                gpu.sort_by(|a, b| b.0.lum_v().total_cmp(&a.0.lum_v()));
                let (gpu, stars): (Vec<GpuStar>, Vec<Star>) = gpu.into_iter().unzip();
                match renderer.alloc_stars(&gpu) {
                    Ok(range) => layer.push(Chunk {
                        center,
                        half: 0.5 * LAYER_CELL_PC,
                        range,
                        lums: gpu.iter().map(|s| s.lum_v()).collect(),
                        max_radius_pc: stars.iter().map(|s| s.radius_pc()).fold(0.0, f64::max),
                        stars,
                    }),
                    Err(e) => {
                        log::warn!("camada {filter:?}: {e}");
                        self.stats.alloc_failures += 1;
                    }
                }
            }
            log::info!(
                "camada {:?}: {} estrelas em {} células",
                filter,
                layer.iter().map(|c| c.stars.len()).sum::<usize>(),
                layer.len()
            );
            self.layers.insert(filter, layer);
        }
        if filter != self.filter {
            self.filter = filter;
            self.nearest_hint = None;
        }
    }

    /// Chunks desenháveis no filtro atual: os da galáxia no nível ativo, ou a camada do catálogo.
    fn visible_chunks(&self) -> Box<dyn Iterator<Item = &Chunk> + '_> {
        match self.filter {
            StarFilter::All => Box::new(
                self.chunks
                    .iter()
                    .filter(|(k, _)| self.active_level.get(k.band as usize) == Some(&k.node.level))
                    .map(|(_, c)| c),
            ),
            f => Box::new(self.layers.get(&f).into_iter().flatten()),
        }
    }

    /// Avança o streaming: pede seleção, recebe resultados, sobe chunks prontos.
    pub fn update(&mut self, renderer: &mut Renderer, camera: DVec3, m_lim: f64, max_stars: f64, chunks_per_radius: f64) {
        // 1. Resultado de seleção.
        if let Ok((sel, ms)) = self.sel_rx.try_recv() {
            self.sel_busy = false;
            self.stats.select_ms = ms;
            self.apply_selection(renderer, sel, camera);
        }
        // 2. Nova seleção quando a câmera andou ou a exposição mudou.
        if !self.sel_busy {
            let need = match self.last_req {
                None => true,
                Some((c, m, b)) => {
                    // Refaz quando a câmera andou uma fração do menor raio de visibilidade relevante.
                    let moved = (c - camera).length();
                    m != m_lim || b != max_stars || moved > self.reselect_distance()
                }
            };
            if need && self.sel_tx.try_send(SelRequest { camera, m_lim, max_stars, chunks_per_radius }).is_ok() {
                self.sel_busy = true;
                self.last_req = Some((camera, m_lim, max_stars));
            }
        }
        // 3. Chunks gerados.
        while let Ok(g) = self.gen_rx.try_recv() {
            self.pending.remove(&g.key);
            let Some((stars, gpu)) = g.data else { continue };
            if !self.desired.contains(&g.key) || self.chunks.contains_key(&g.key) {
                continue;
            }
            if stars.is_empty() {
                continue;
            }
            match renderer.alloc_stars(&gpu) {
                Ok(range) => {
                    let lums = gpu.iter().map(|s| s.lum_v()).collect();
                    let max_radius_pc = stars.iter().map(|s| s.radius_pc()).fold(0.0, f64::max);
                    self.chunks.insert(
                        g.key,
                        Chunk { center: g.key.node.center(), half: g.key.node.half_size(), range, lums, stars, max_radius_pc },
                    );
                }
                Err(e) => {
                    self.stats.alloc_failures += 1;
                    log::warn!("buffer de estrelas cheio ({e}); chunk {:?} descartado", g.key);
                }
            }
        }
        // 4. Troca de nível por banda quando o novo nível terminou de carregar.
        if self.have_selection {
            for b in 0..self.target_level.len() {
                if self.active_level[b] != self.target_level[b] && !self.pending.iter().any(|k| k.band as usize == b) {
                    self.active_level[b] = self.target_level[b];
                    let lvl = self.target_level[b];
                    let dead: Vec<ChunkKey> =
                        self.chunks.keys().filter(|k| k.band as usize == b && k.node.level != lvl).copied().collect();
                    for k in dead {
                        if let Some(c) = self.chunks.remove(&k) {
                            renderer.free_stars(c.range);
                        }
                    }
                }
            }
        }
        self.stats.chunks_loaded = self.chunks.len();
        self.stats.chunks_pending = self.pending.len();
        self.stats.stars_loaded = self.chunks.values().map(|c| c.range.count as u64).sum();
    }

    /// Distância que a câmera pode andar antes de valer refazer a seleção: uma fração do tamanho
    /// do menor chunk carregado (os chunks pequenos são os que entram e saem primeiro).
    fn reselect_distance(&self) -> f64 {
        let min_half = self.desired.iter().map(|k| k.node.half_size()).fold(f64::INFINITY, f64::min);
        if min_half.is_finite() {
            0.25 * min_half
        } else {
            0.0
        }
    }

    fn apply_selection(&mut self, renderer: &mut Renderer, sel: Selection, camera: DVec3) {
        self.m_lim_eff = sel.m_lim_eff;
        self.expected_stars = sel.expected_stars;
        let levels: Vec<u8> = sel.band_levels.to_vec();
        if !self.have_selection {
            self.active_level = levels.clone();
            self.have_selection = true;
        }
        self.target_level = levels;
        self.desired.clear();
        self.desired.extend(sel.chunks.iter().copied());
        *self.desired_shared.write().unwrap() = self.desired.clone();

        // Descarta o que não é mais desejado, exceto chunks do nível ainda ativo de uma banda em
        // transição (continuam na tela até o nível novo ficar pronto).
        let (active, target, desired) = (&self.active_level, &self.target_level, &self.desired);
        let dead: Vec<ChunkKey> = self
            .chunks
            .keys()
            .filter(|k| {
                let b = k.band as usize;
                if desired.contains(k) {
                    return false;
                }
                !(active[b] != target[b] && k.node.level == active[b])
            })
            .copied()
            .collect();
        for k in dead {
            if let Some(c) = self.chunks.remove(&k) {
                renderer.free_stars(c.range);
            }
        }

        // Dispara a geração do que falta, do mais próximo para o mais distante.
        let mut todo: Vec<ChunkKey> =
            sel.chunks.into_iter().filter(|k| !self.chunks.contains_key(k) && !self.pending.contains(k)).collect();
        todo.sort_by(|a, b| a.node.distance_to(camera).total_cmp(&b.node.distance_to(camera)));
        for key in todo {
            self.pending.insert(key);
            let galaxy = self.galaxy.clone();
            let tx = self.gen_tx.clone();
            let desired = self.desired_shared.clone();
            rayon::spawn_fifo(move || {
                if !desired.read().unwrap().contains(&key) {
                    let _ = tx.send(Generated { key, data: None });
                    return;
                }
                let stars = galaxy.generate_chunk(key);
                let origin = key.node.center();
                let gpu: Vec<GpuStar> = stars.iter().map(|s| s.to_gpu(origin)).collect();
                let _ = tx.send(Generated { key, data: Some((stars, gpu)) });
            });
        }
    }

    /// Monta os draws e a lista near do quadro.
    pub fn build_draws(&mut self, p: &CullParams, draws: &mut Vec<StarDraw>, near: &mut Vec<NearStar>) {
        draws.clear();
        near.clear();
        let px_to_tan = 2.0 * p.tan_y / p.height_px;
        let nx = (1.0 + p.tan_x * p.tan_x).sqrt();
        let ny = (1.0 + p.tan_y * p.tan_y).sqrt();
        // Distância (em raios estelares) dentro da qual o disco pode passar de ~0.25 px.
        let disk_reach = 4.0 / px_to_tan;
        let mut near_idx: Vec<u32> = Vec::new();
        let mut submitted = 0u64;
        let mut drawn = 0usize;
        for c in self.visible_chunks() {
            let rel = c.center - p.cam_now;
            let min_dist = (rel.abs() - DVec3::splat(c.half)).max(DVec3::ZERO).length();

            // Estrelas próximas: decididas aqui em f64 e retiradas dos draws do chunk.
            let near_radius = (c.half * NEAR_HALF_FRACTION).max(c.max_radius_pc * disk_reach);
            near_idx.clear();
            if min_dist < near_radius {
                let r2 = near_radius * near_radius;
                for (i, s) in c.stars.iter().enumerate() {
                    if (s.pos - p.cam_now).length_squared() < r2 {
                        near_idx.push(i as u32);
                        near.push(s.to_near(p.cam_now));
                    }
                }
            }

            // Corte de brilho pelo prefixo (estrelas ordenadas por luminosidade decrescente).
            let md2 = (min_dist * min_dist).max(1e-30);
            let lum_min = p.e_cut_v * md2 / p.k;
            let count = c.lums.partition_point(|&l| l as f64 >= lum_min * 0.98) as u32;
            if count == 0 {
                continue;
            }

            // Frustum contra a esfera envolvente, com margem para o maior sprite possível do chunk.
            let e_max = c.lums[0] as f64 * p.k * p.lut_max / md2;
            let sprite_px = (5.0 * (e_max / std::f64::consts::TAU).sqrt() + 4.0).min(2048.0);
            let margin = (sprite_px + p.extra_margin_px) * px_to_tan;
            let pc = p.view * rel;
            let depth = -pc.z;
            let radius = c.half * 1.732_050_8;
            let (tx, ty) = (p.tan_x + margin, p.tan_y + margin);
            let (mx, my) = ((1.0 + tx * tx).sqrt().max(nx), (1.0 + ty * ty).sqrt().max(ny));
            if depth < -radius || (pc.x.abs() - depth * tx) / mx > radius || (pc.y.abs() - depth * ty) / my > radius {
                continue;
            }

            let lum_bright = p.bright_energy * md2 / p.k;
            let bright = c.lums.partition_point(|&l| l as f64 >= lum_bright) as u32;
            let offset_now = rel.as_vec3();
            let offset_open = (c.center - p.cam_open).as_vec3();
            let mut push = |a: u32, b: u32| {
                if b > a {
                    draws.push(StarDraw {
                        first: c.range.first + a,
                        count: b - a,
                        bright_count: bright.saturating_sub(a).min(b - a),
                        min_dist: min_dist as f32,
                        offset_now,
                        offset_open,
                        near_radius: 0.0,
                    });
                    submitted += (b - a) as u64;
                }
            };
            let mut start = 0u32;
            for &i in &near_idx {
                if i >= count {
                    break;
                }
                push(start, i);
                start = i + 1;
            }
            push(start, count);
            drawn += 1;
        }
        self.stats.chunks_drawn = drawn;
        self.stats.stars_submitted = submitted;
        self.stats.near_stars = near.len();
    }

    /// Estrela mais próxima da câmera entre as carregadas (poda por distância do chunk).
    pub fn nearest(&mut self, cam: DVec3) -> Option<Nearest> {
        let mut best: Option<Star> = self.nearest_hint;
        let mut best_d2 = best.map_or(f64::INFINITY, |s| (s.pos - cam).length_squared());
        for c in self.visible_chunks() {
            let md2 = ((c.center - cam).abs() - DVec3::splat(c.half)).max(DVec3::ZERO).length_squared();
            if md2 >= best_d2 {
                continue;
            }
            for s in &c.stars {
                let d2 = (s.pos - cam).length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(*s);
                }
            }
        }
        self.nearest_hint = best;
        best.map(|star| Nearest { star, dist: best_d2.sqrt() })
    }

    /// Estrela visível mais próxima do raio `dir` (mundo, normalizado): menor distância angular
    /// entre as que depositam energia ≥ `e_pick`, dentro de `max_angle` rad.
    pub fn pick(&self, cam: DVec3, dir: DVec3, max_angle: f64, k: f64, e_pick: f64) -> Option<Star> {
        let cos_max = max_angle.cos();
        let mut best: Option<(f64, Star)> = None;
        for c in self.visible_chunks() {
            // Poda: o cone de seleção tem de tocar a esfera envolvente do chunk.
            let rel = c.center - cam;
            let radius = c.half * 1.732_050_8;
            let along = rel.dot(dir);
            if along < -radius {
                continue;
            }
            let perp = (rel - dir * along).length();
            if perp > radius + along.max(0.0) * max_angle.tan() + radius {
                continue;
            }
            for s in &c.stars {
                let r = s.pos - cam;
                let d2 = r.length_squared();
                if (s.lum_v as f64) * k < e_pick * d2 {
                    continue;
                }
                let cosang = r.dot(dir) / d2.sqrt();
                if cosang < cos_max {
                    continue;
                }
                // Prefere a mais alinhada; entre quase empatadas, a mais brilhante.
                let score = (1.0 - cosang) / ((s.lum_v as f64) * k / d2).max(1e-30).powf(0.15);
                if best.as_ref().map_or(true, |(b, _)| score < *b) {
                    best = Some((score, *s));
                }
            }
        }
        best.map(|(_, s)| s)
    }
}
