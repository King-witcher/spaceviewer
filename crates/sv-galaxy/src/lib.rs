//! Via Láctea procedural determinística, estatisticamente fiel ao diagrama HR.
//!
//! * [`model`]: densidade estelar por população e poeira em forma fechada (espelhada em GLSL:
//!   [`GALAXY_MODEL_GLSL`]).
//! * [`popsyn`]: síntese de populações (IMF + SFH + evolução estelar) → tabelas por banda.
//! * [`Galaxy::generate_chunk`]: estrelas de um chunk = (banda de luminosidade, nó da octree em
//!   QUALQUER nível espacial), ordenadas por luminosidade decrescente, procedurais + catálogo. O
//!   conjunto de estrelas de uma região é o mesmo seja qual for o nível em que ela é pedida.
//! * [`Galaxy::select_chunks`]: chunks visíveis para uma câmera e magnitude limite, com orçamento.
//!
//! Determinismo: o conteúdo de um chunk depende só da sua chave (PRNG próprio semeado por
//! `NodeKey::seed()`), nunca da ordem de geração, do thread ou de versões de crates.

pub mod generate;
pub mod grid;
pub mod model;
pub mod popsyn;
pub mod rng;
mod select;
pub mod unresolved;

use std::collections::HashMap;

use glam::DVec3;
use sv_core::octree::{band_level, NodeKey};
use sv_core::photometry::M_SUN_V;
use sv_core::Star;

pub use generate::{LEAF_MAX, MAX_SPATIAL_LEVEL};
pub use model::{density, dust_av_per_pc, extinction_av, N_POP, POP_NAMES};
pub use popsyn::{Attr, BandTable, PopTables, FAINT_LUM_MV_MIN, FAINT_LUM_MV_STEP, FAINT_LUM_N, FAINT_TEFF_N};
pub use select::{band_spatial_levels, Selection};
pub use unresolved::{ccm89, optical_depth_av, ray_root_span, EXT_K_RGB, EXT_LAMBDA_NM, RAY_EPS_C, RAY_EPS_S, RAY_EPS_Z, RAY_H0, RAY_RC0, RAY_S0, RAY_Z1};

/// Espelho GLSL (f32) das funções de densidade estelar e de poeira de [`model`].
pub const GALAXY_MODEL_GLSL: &str = include_str!("../glsl/galaxy_model.glsl");

/// Hasher para chaves de nó empacotadas em u64 (finalizador do splitmix64): ~5× mais rápido que
/// o SipHash padrão (mapa das integrais do halo pré-calculadas).
#[derive(Default, Clone, Copy)]
pub(crate) struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(self.0 ^ b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        let mut x = v;
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        self.0 = x ^ (x >> 31);
    }
}

type KeyBuild = std::hash::BuildHasherDefault<KeyHasher>;
pub(crate) type KeyMap<V> = HashMap<u64, V, KeyBuild>;

/// Número de bandas de luminosidade (= `sv_core::octree::MAX_LEVEL + 1`; banda = `band_level(M_V)`).
pub const N_BANDS: usize = popsyn::NL;

/// Chunk: as estrelas da banda de luminosidade `band` dentro da caixa do nó `node`, que pode
/// estar em qualquer nível espacial (0..=[`MAX_SPATIAL_LEVEL`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkKey {
    pub band: u8,
    pub node: NodeKey,
}

/// Nível da grade de Morton do catálogo (21 bits por eixo).
const CAT_LEVEL: u8 = 21;

#[derive(Clone, Copy, Debug)]
pub(crate) struct CatEntry {
    pub morton: u64,
    pub star: Star,
}

#[inline]
fn spread21(v: u32) -> u64 {
    let mut x = v as u64 & 0x1F_FFFF;
    x = (x | x << 32) & 0x1F_0000_0000_FFFF;
    x = (x | x << 16) & 0x1F_0000_FF00_00FF;
    x = (x | x << 8) & 0x100F_00F0_0F00_F00F;
    x = (x | x << 4) & 0x10C3_0C30_C30C_30C3;
    (x | x << 2) & 0x1249_2492_4924_9249
}

#[inline]
fn morton(x: u32, y: u32, z: u32) -> u64 {
    spread21(x) | spread21(y) << 1 | spread21(z) << 2
}

pub struct Galaxy {
    pub(crate) grid: grid::Grid,
    pub(crate) pops: Vec<PopTables>,
    /// Contagens sorteadas da raiz, por banda.
    pub(crate) roots: [generate::State; N_BANDS],
    /// Estrelas de catálogo por banda, ordenadas pelo código de Morton (nível 21) da posição.
    catalog: Vec<Vec<CatEntry>>,
    catalog_len: usize,
    m_complete: f64,
    /// Procedural descartada se lum_v > filter_c · d²(Sol).
    pub(crate) filter_c: f64,
}

impl Galaxy {
    /// Constrói a galáxia. `catalog`: estrelas reais (em coordenadas de mundo), indexadas pela
    /// banda da sua magnitude absoluta e pela posição. Estrelas procedurais que, vistas do Sol,
    /// seriam mais brilhantes que `m_complete` são descartadas (o catálogo é completo até ali).
    /// `Galaxy::new(vec![], f64::NEG_INFINITY)` = só procedural, sem filtro.
    pub fn new(catalog: Vec<Star>, m_complete: f64) -> Galaxy {
        let t0 = std::time::Instant::now();
        let (pops, grid) = rayon::join(popsyn::build_all, || grid::Grid::new(*model::model()));
        let roots = generate::root_states(&grid, &pops);
        let mut bands: Vec<Vec<CatEntry>> = vec![Vec::new(); N_BANDS];
        let mut dropped = 0usize;
        let catalog_len = catalog.len();
        for s in catalog {
            match NodeKey::containing(s.pos, CAT_LEVEL) {
                Some(k) => bands[(band_level(s.abs_mag()) as usize).min(N_BANDS - 1)].push(CatEntry { morton: morton(k.x, k.y, k.z), star: s }),
                None => dropped += 1,
            }
        }
        for v in &mut bands {
            v.sort_by(|a, b| a.morton.cmp(&b.morton).then(b.star.lum_v.total_cmp(&a.star.lum_v)).then(a.star.catalog_index.cmp(&b.star.catalog_index)));
        }
        if dropped > 0 {
            log::warn!("sv-galaxy: {dropped} estrelas de catálogo fora do cubo raiz foram ignoradas");
        }
        let filter_c = 10f64.powf(-0.4 * (m_complete - M_SUN_V)) / 100.0;
        log::info!("sv-galaxy: galáxia construída em {:.0} ms ({} estrelas de catálogo)", t0.elapsed().as_secs_f64() * 1e3, catalog_len);
        Galaxy { grid, pops, roots, catalog: bands, catalog_len, m_complete, filter_c }
    }

    /// Estrelas do chunk: procedurais + catálogo da banda dentro da caixa do nó, ordenadas por
    /// `lum_v` decrescente (empates: catálogo antes). A caixa é semiaberta, [mín, máx), como em
    /// `NodeKey::containing`: a união dos 8 filhos é exatamente o pai. Thread-safe. O custo é
    /// proporcional ao número de estrelas: pedir uma banda fraca num nó enorme (bilhões de
    /// estrelas) é erro de quem chama — use [`Galaxy::expected_chunk_count`] antes, na dúvida.
    pub fn generate_chunk(&self, key: ChunkKey) -> Vec<Star> {
        generate::generate(self, key)
    }

    /// Número exato de estrelas PROCEDURAIS do chunk (antes do filtro de completeza) + catálogo.
    pub fn chunk_count(&self, key: ChunkKey) -> u64 {
        generate::count(self, key)
    }

    /// Número esperado (λ) de estrelas procedurais do chunk. O(1), sem sorteio.
    pub fn expected_chunk_count(&self, key: ChunkKey) -> f64 {
        let band = key.band as usize;
        if band >= N_BANDS || key.node.level > MAX_SPATIAL_LEVEL {
            return 0.0;
        }
        let i = self.grid.node_integrals(key.node);
        (0..N_POP).map(|p| i[p] * self.pops[p].frac[band]).sum()
    }

    /// Entradas de catálogo da banda no nó de nível ≤ 21 que contém `node` (o próprio nó se o
    /// seu nível for ≤ 21; quem chama filtra pela caixa nos níveis mais fundos).
    pub(crate) fn catalog_range(&self, band: usize, node: NodeKey) -> &[CatEntry] {
        let v = &self.catalog[band];
        if v.is_empty() {
            return &[];
        }
        let sh = node.level.saturating_sub(CAT_LEVEL);
        let (l, x, y, z) = (node.level - sh, node.x >> sh, node.y >> sh, node.z >> sh);
        let bits = 3 * (CAT_LEVEL - l) as u32;
        let m0 = morton(x, y, z);
        // prefixo de Morton do nó: códigos em [m0 << bits, (m0 + 1) << bits)
        let a = v.partition_point(|e| (e.morton >> bits) < m0);
        let b = a + v[a..].partition_point(|e| (e.morton >> bits) <= m0);
        &v[a..b]
    }

    /// Chama `f` para cada estrela de catálogo do chunk.
    pub(crate) fn catalog_for_each(&self, key: ChunkKey, mut f: impl FnMut(&Star)) {
        let range = self.catalog_range(key.band as usize, key.node);
        if key.node.level <= CAT_LEVEL {
            range.iter().for_each(|e| f(&e.star));
        } else {
            for e in range {
                if NodeKey::containing(e.star.pos, key.node.level) == Some(key.node) {
                    f(&e.star);
                }
            }
        }
    }

    pub fn catalog_len(&self) -> usize {
        self.catalog_len
    }

    pub fn m_complete(&self) -> f64 {
        self.m_complete
    }

    /// Densidade estelar (estrelas/pc³) de cada população em `pos` (forma fechada).
    pub fn density(&self, pos: DVec3) -> [f64; N_POP] {
        self.grid.model.density(pos)
    }

    /// Tabelas de síntese da população `pop` (frações por banda, modelos, luz fraca acumulada).
    pub fn population(&self, pop: usize) -> &PopTables {
        &self.pops[pop]
    }

    /// Luminosidade V média por estrela da população `pop` contando só as estrelas mais fracas
    /// que `m_v` (para a luz não resolvida: emissividade = densidade × este valor).
    pub fn mean_lum_fainter_than(&self, pop: usize, m_v: f64) -> f64 {
        self.pops[pop].mean_lum_fainter_than(m_v)
    }

    /// A mesma tabela, crua: `FAINT_LUM_N` entradas, M_V = `FAINT_LUM_MV_MIN` + i·`FAINT_LUM_MV_STEP`.
    pub fn faint_lum_table(&self, pop: usize) -> &[f32] {
        &self.pops[pop].faint_lum
    }

    /// Número esperado de estrelas de cada população (todas as bandas) dentro da caixa do nó
    /// (qualquer nível espacial). O(1).
    pub fn expected_node_stars(&self, node: NodeKey) -> [f64; N_POP] {
        if node.level > MAX_SPATIAL_LEVEL {
            return [0.0; N_POP];
        }
        self.grid.node_integrals(node)
    }

    /// Número esperado de estrelas de cada população dentro do cubo raiz (todas as bandas).
    pub fn total_stars(&self) -> [f64; N_POP] {
        self.grid.node_integrals(NodeKey::ROOT)
    }
}
