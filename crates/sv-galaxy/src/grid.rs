//! Integrais da densidade em caixas da octree, em tempo O(1).
//!
//! A geração e a contagem usam a MESMA representação da densidade:
//! * populações de disco: separáveis, ρ = S(x,y)·exp(−|z|/h). S é o interpolante BILINEAR de uma
//!   malha de 128 pc (= nó do nível 9) alinhada à octree; a integral em z é analítica. Para nós
//!   maiores que a célula usa-se uma tabela de áreas somadas (4 consultas); para nós menores, o
//!   valor do interpolante no centro (exato para funções multilineares).
//! * bojo: interpolante TRILINEAR numa malha de 128 pc em torno do centro + tabela de volumes
//!   somados.
//! * halo: lei de potência suave; quadratura de Gauss–Legendre direta quando a caixa é pequena
//!   perto da distância ao centro, e mapa pré-calculado para os poucos nós grandes junto ao centro.
//!
//! Como contagem e posições saem da mesma função contínua por partes, a soma dos filhos é igual
//! ao pai e não há degraus de densidade entre células.

use crate::KeyMap;

use glam::DVec3;
use rayon::prelude::*;
use sv_core::octree::{NodeKey, MAX_LEVEL, ROOT_HALF};

use crate::model::{Model, DISK_HZ, HALO_Q, HALO_RC, N_DISK, N_POP, POP_BULGE, POP_HALO};

/// Nível cujo nó tem o tamanho da célula da malha.
pub const CELL_LEVEL: u8 = 9;
pub const CELL: f64 = 128.0;
/// Células por lado da malha do disco (cobre todo o cubo raiz).
pub const NC: usize = 512;
const NV: usize = NC + 1;

/// Região do bojo em índices globais de célula: x,y ∈ [−8192, 8192), z ∈ [−4096, 4096).
pub const BULGE_I0: [usize; 3] = [192, 192, 224];
pub const BULGE_N: [usize; 3] = [128, 128, 64];
const BVX: usize = BULGE_N[0] + 1;
const BVY: usize = BULGE_N[1] + 1;
const BVZ: usize = BULGE_N[2] + 1;

/// Critério de suavidade do halo: caixa "pequena" se diagonal esticada ≤ fração de m_min.
const HALO_SMOOTH: f64 = 0.30;
const HALO_TINY: f64 = 0.04;

#[inline(always)]
pub fn pack_key(k: NodeKey) -> u64 {
    (k.level as u64) << 54 | (k.x as u64) << 36 | (k.y as u64) << 18 | k.z as u64
}

#[inline(always)]
pub fn node_size(level: u8) -> f64 {
    2.0 * ROOT_HALF / (1u64 << level) as f64
}

#[inline(always)]
pub fn node_min(k: NodeKey) -> DVec3 {
    let s = node_size(k.level);
    DVec3::new(-ROOT_HALF + k.x as f64 * s, -ROOT_HALF + k.y as f64 * s, -ROOT_HALF + k.z as f64 * s)
}

/// Faixa vertical de um nó: distância do plano à face mais próxima e lado em que o nó está.
#[derive(Clone, Copy, Debug)]
pub struct ZRange {
    /// |z| da face mais próxima do plano (0 para a raiz).
    pub near: f64,
    /// z da face mais próxima do plano.
    pub z_near: f64,
    /// +1 acima do plano, −1 abaixo, 0 = raiz (os dois lados).
    pub sign: f64,
}

#[inline(always)]
pub fn z_range(k: NodeKey) -> ZRange {
    if k.level == 0 {
        return ZRange { near: 0.0, z_near: 0.0, sign: 0.0 };
    }
    let s = node_size(k.level);
    let z0 = -ROOT_HALF + k.z as f64 * s;
    if z0 >= 0.0 {
        ZRange { near: z0, z_near: z0, sign: 1.0 }
    } else {
        ZRange { near: -(z0 + s), z_near: z0 + s, sign: -1.0 }
    }
}

pub struct Grid {
    pub model: Model,
    /// Valores de S(x,y) nos vértices da malha, 4 populações de disco intercaladas.
    disk: Vec<[f32; N_DISK]>,
    /// Soma acumulada das integrais das células (∫S dx dy).
    disk_sat: Vec<[f64; N_DISK]>,
    bulge: Vec<f32>,
    bulge_svt: Vec<f64>,
    halo_map: KeyMap<f64>,
    /// `zq[nível][p]` = 1 − exp(−D/h_p), D = lado do nó.
    pub zq: [[f64; N_DISK]; 32],
}

impl Grid {
    pub fn new(model: Model) -> Grid {
        // Disco.
        let disk: Vec<[f32; N_DISK]> = (0..NV)
            .into_par_iter()
            .flat_map_iter(|j| {
                let y = -ROOT_HALF + j as f64 * CELL;
                (0..NV).map(move |i| {
                    let x = -ROOT_HALF + i as f64 * CELL;
                    let s = model.disk_surface(x, y);
                    [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32]
                })
            })
            .collect();
        let mut disk_sat = vec![[0.0f64; N_DISK]; NV * NV];
        for j in 0..NC {
            let mut row = [0.0f64; N_DISK];
            for i in 0..NC {
                for p in 0..N_DISK {
                    let c = disk[j * NV + i][p] as f64 + disk[j * NV + i + 1][p] as f64 + disk[(j + 1) * NV + i][p] as f64 + disk[(j + 1) * NV + i + 1][p] as f64;
                    row[p] += c * (0.25 * CELL * CELL);
                    disk_sat[(j + 1) * NV + i + 1][p] = disk_sat[j * NV + i + 1][p] + row[p];
                }
            }
        }
        // Bojo.
        let bulge: Vec<f32> = (0..BVZ)
            .into_par_iter()
            .flat_map_iter(|k| {
                let z = -ROOT_HALF + (BULGE_I0[2] + k) as f64 * CELL;
                (0..BVY * BVX).map(move |ji| {
                    let (j, i) = (ji / BVX, ji % BVX);
                    let x = -ROOT_HALF + (BULGE_I0[0] + i) as f64 * CELL;
                    let y = -ROOT_HALF + (BULGE_I0[1] + j) as f64 * CELL;
                    model.bulge(x, y, z) as f32
                })
            })
            .collect();
        let bv = |i: usize, j: usize, k: usize| bulge[(k * BVY + j) * BVX + i] as f64;
        let mut bulge_svt = vec![0.0f64; BVX * BVY * BVZ];
        let idx = |i: usize, j: usize, k: usize| (k * BVY + j) * BVX + i;
        for k in 0..BULGE_N[2] {
            for j in 0..BULGE_N[1] {
                let mut row = 0.0;
                for i in 0..BULGE_N[0] {
                    let c = bv(i, j, k) + bv(i + 1, j, k) + bv(i, j + 1, k) + bv(i + 1, j + 1, k) + bv(i, j, k + 1) + bv(i + 1, j, k + 1) + bv(i, j + 1, k + 1) + bv(i + 1, j + 1, k + 1);
                    row += c * (0.125 * CELL * CELL * CELL);
                    // P(i+1,j+1,k+1) = linha + P(i+1,j,k+1) + P(i+1,j+1,k) − P(i+1,j,k)
                    bulge_svt[idx(i + 1, j + 1, k + 1)] = row + bulge_svt[idx(i + 1, j, k + 1)] + bulge_svt[idx(i + 1, j + 1, k)] - bulge_svt[idx(i + 1, j, k)];
                }
            }
        }
        let mut zq = [[0.0; N_DISK]; 32];
        for (l, row) in zq.iter_mut().enumerate() {
            for p in 0..N_DISK {
                row[p] = -(-node_size(l as u8) / DISK_HZ[p]).exp_m1();
            }
        }
        let mut g = Grid { model, disk, disk_sat, bulge, bulge_svt, halo_map: KeyMap::default(), zq };
        let mut map = KeyMap::default();
        g.halo_build(NodeKey::ROOT, &mut map);
        g.halo_map = map;
        g
    }

    // ------------------------------------------------------------------ disco

    #[inline(always)]
    pub fn disk_vertex(&self, i: usize, j: usize) -> &[f32; N_DISK] {
        &self.disk[j * NV + i]
    }

    /// Interpolante bilinear das 4 populações no ponto (fx, fy) ∈ [0,1]² da célula (ci, cj).
    #[inline(always)]
    pub fn disk_bilinear(&self, ci: usize, cj: usize, fx: f64, fy: f64) -> [f64; N_DISK] {
        let a = self.disk_vertex(ci, cj);
        let b = self.disk_vertex(ci + 1, cj);
        let c = self.disk_vertex(ci, cj + 1);
        let d = self.disk_vertex(ci + 1, cj + 1);
        let (w00, w10, w01, w11) = ((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);
        std::array::from_fn(|p| a[p] as f64 * w00 + b[p] as f64 * w10 + c[p] as f64 * w01 + d[p] as f64 * w11)
    }

    /// ∫S dx dy das 4 populações de disco no retângulo xy do nó.
    #[inline]
    pub fn disk_area_integrals(&self, k: NodeKey) -> [f64; N_DISK] {
        if k.level < CELL_LEVEL {
            let sh = CELL_LEVEL - k.level;
            let (i0, j0) = ((k.x as usize) << sh, (k.y as usize) << sh);
            let n = 1usize << sh;
            let (a, b, c, d) = (&self.disk_sat[j0 * NV + i0], &self.disk_sat[j0 * NV + i0 + n], &self.disk_sat[(j0 + n) * NV + i0], &self.disk_sat[(j0 + n) * NV + i0 + n]);
            std::array::from_fn(|p| (d[p] - b[p] - c[p] + a[p]).max(0.0))
        } else {
            let sh = k.level - CELL_LEVEL;
            let inv = 1.0 / (1u32 << sh) as f64;
            let mask = (1u32 << sh) - 1;
            let fx = ((k.x & mask) as f64 + 0.5) * inv;
            let fy = ((k.y & mask) as f64 + 0.5) * inv;
            let v = self.disk_bilinear((k.x >> sh) as usize, (k.y >> sh) as usize, fx, fy);
            let area = (CELL * inv) * (CELL * inv);
            std::array::from_fn(|p| v[p] * area)
        }
    }

    /// ∫exp(−|z|/h) dz na faixa vertical do nó, por população de disco.
    #[inline]
    pub fn disk_z_integrals(&self, k: NodeKey) -> [f64; N_DISK] {
        let zr = z_range(k);
        let q = &self.zq[k.level as usize];
        if k.level == 0 {
            return std::array::from_fn(|p| 2.0 * DISK_HZ[p] * -(-ROOT_HALF / DISK_HZ[p]).exp_m1());
        }
        std::array::from_fn(|p| DISK_HZ[p] * (-zr.near / DISK_HZ[p]).exp() * q[p])
    }

    // ------------------------------------------------------------------ bojo

    /// Os 8 valores do interpolante nos vértices da célula LOCAL (i, j, k) do bojo, na ordem
    /// (x, y, z) = 000, 100, 010, 110, 001, 101, 011, 111.
    #[inline(always)]
    pub fn bulge_cell(&self, i: usize, j: usize, k: usize) -> [f64; 8] {
        let b = (k * BVY + j) * BVX + i;
        let t = b + BVY * BVX;
        let v = &self.bulge;
        [v[b] as f64, v[b + 1] as f64, v[b + BVX] as f64, v[b + BVX + 1] as f64, v[t] as f64, v[t + 1] as f64, v[t + BVX] as f64, v[t + BVX + 1] as f64]
    }

    /// Faixa de células locais do bojo coberta pelo nó (nível < CELL_LEVEL): ([i0;3], [i1;3]) ou None.
    #[inline]
    pub fn bulge_cell_range(&self, k: NodeKey) -> Option<([usize; 3], [usize; 3])> {
        let sh = CELL_LEVEL - k.level;
        let n = 1usize << sh;
        let g0 = [(k.x as usize) << sh, (k.y as usize) << sh, (k.z as usize) << sh];
        let mut lo = [0; 3];
        let mut hi = [0; 3];
        for a in 0..3 {
            let l = g0[a].max(BULGE_I0[a]);
            let h = (g0[a] + n).min(BULGE_I0[a] + BULGE_N[a]);
            if h <= l {
                return None;
            }
            lo[a] = l - BULGE_I0[a];
            hi[a] = h - BULGE_I0[a];
        }
        Some((lo, hi))
    }

    /// Célula local do bojo, posição fracionária do canto mínimo e fração do lado, para um nó de
    /// nível ≥ CELL_LEVEL.
    #[inline]
    pub fn bulge_cell_of(&self, k: NodeKey) -> Option<([usize; 3], [f64; 3], f64)> {
        let sh = k.level - CELL_LEVEL;
        let inv = 1.0 / (1u32 << sh) as f64;
        let mask = (1u32 << sh) - 1;
        let g = [(k.x >> sh) as usize, (k.y >> sh) as usize, (k.z >> sh) as usize];
        for a in 0..3 {
            if g[a] < BULGE_I0[a] || g[a] >= BULGE_I0[a] + BULGE_N[a] {
                return None;
            }
        }
        let f = [(k.x & mask) as f64 * inv, (k.y & mask) as f64 * inv, (k.z & mask) as f64 * inv];
        Some(([g[0] - BULGE_I0[0], g[1] - BULGE_I0[1], g[2] - BULGE_I0[2]], f, inv))
    }

    #[inline]
    pub fn bulge_integral(&self, k: NodeKey) -> f64 {
        if k.level < CELL_LEVEL {
            let Some((lo, hi)) = self.bulge_cell_range(k) else { return 0.0 };
            let p = |i: usize, j: usize, kk: usize| self.bulge_svt[(kk * BVY + j) * BVX + i];
            let s = p(hi[0], hi[1], hi[2]) - p(lo[0], hi[1], hi[2]) - p(hi[0], lo[1], hi[2]) - p(hi[0], hi[1], lo[2]) + p(lo[0], lo[1], hi[2]) + p(lo[0], hi[1], lo[2]) + p(hi[0], lo[1], lo[2])
                - p(lo[0], lo[1], lo[2]);
            s.max(0.0)
        } else {
            let Some((c, f, inv)) = self.bulge_cell_of(k) else { return 0.0 };
            let v = self.bulge_cell(c[0], c[1], c[2]);
            let s = CELL * inv;
            trilinear(&v, f[0] + 0.5 * inv, f[1] + 0.5 * inv, f[2] + 0.5 * inv) * s * s * s
        }
    }

    // ------------------------------------------------------------------ halo

    /// (m_min, diagonal esticada): m_min² = r_q² do ponto da caixa mais próximo do centro + r_c².
    #[inline(always)]
    pub fn halo_scale(min: DVec3, size: f64) -> (f64, f64) {
        let near = |a: f64| if a > 0.0 { a } else if a + size < 0.0 { a + size } else { 0.0 };
        let (nx, ny, nz) = (near(min.x), near(min.y), near(min.z));
        let m2 = nx * nx + ny * ny + nz * nz * (1.0 / (HALO_Q * HALO_Q)) + HALO_RC * HALO_RC;
        const DIAG: f64 = 2.090_561_5; // sqrt(2 + 1/q²), q = 0.65
        (m2.sqrt(), size * DIAG)
    }

    /// `true` se a densidade do halo varia pouco na caixa (pode-se amostrar por rejeição).
    #[inline(always)]
    pub fn halo_is_smooth(min: DVec3, size: f64) -> bool {
        let (m, d) = Self::halo_scale(min, size);
        d <= HALO_SMOOTH * m
    }

    /// Densidade máxima do halo na caixa (no ponto mais próximo do centro).
    #[inline(always)]
    pub fn halo_max(&self, min: DVec3, size: f64) -> f64 {
        let (m, _) = Self::halo_scale(min, size);
        self.model.n_halo / (m * m * m)
    }

    fn halo_quad(&self, min: DVec3, size: f64, tiny: bool) -> f64 {
        let v = size * size * size;
        if tiny {
            let c = min + DVec3::splat(0.5 * size);
            return self.model.halo(c.x, c.y, c.z) * v;
        }
        const G: [f64; 2] = [0.5 - 0.288_675_134_594_812_9, 0.5 + 0.288_675_134_594_812_9];
        let mut s = 0.0;
        for gz in G {
            for gy in G {
                for gx in G {
                    s += self.model.halo(min.x + gx * size, min.y + gy * size, min.z + gz * size);
                }
            }
        }
        s * 0.125 * v
    }

    fn halo_build(&self, k: NodeKey, map: &mut KeyMap<f64>) -> f64 {
        let (min, size) = (node_min(k), node_size(k.level));
        let (m, d) = Self::halo_scale(min, size);
        if d <= HALO_SMOOTH * m || k.level >= MAX_LEVEL {
            return self.halo_quad(min, size, d <= HALO_TINY * m);
        }
        let s: f64 = k.children().iter().map(|c| self.halo_build(*c, map)).sum();
        map.insert(pack_key(k), s);
        s
    }

    #[inline]
    pub fn halo_integral(&self, k: NodeKey) -> f64 {
        let (min, size) = (node_min(k), node_size(k.level));
        let (m, d) = Self::halo_scale(min, size);
        if d <= HALO_SMOOTH * m || k.level >= MAX_LEVEL {
            return self.halo_quad(min, size, d <= HALO_TINY * m);
        }
        match self.halo_map.get(&pack_key(k)) {
            Some(v) => *v,
            None => self.halo_quad(min, size, false),
        }
    }

    // ------------------------------------------------------------------ tudo

    /// ∫ρ_p dV na caixa do nó, para cada população (número de estrelas de todas as bandas).
    #[inline]
    pub fn node_integrals(&self, k: NodeKey) -> [f64; N_POP] {
        let a = self.disk_area_integrals(k);
        let z = self.disk_z_integrals(k);
        let mut out = [0.0; N_POP];
        for p in 0..N_DISK {
            out[p] = a[p] * z[p];
        }
        out[POP_BULGE] = self.bulge_integral(k);
        out[POP_HALO] = self.halo_integral(k);
        out
    }
}

/// Interpolação trilinear de 8 vértices (ordem 000, 100, 010, 110, 001, 101, 011, 111).
#[inline(always)]
pub fn trilinear(v: &[f64; 8], fx: f64, fy: f64, fz: f64) -> f64 {
    let x0 = v[0] + (v[1] - v[0]) * fx;
    let x1 = v[2] + (v[3] - v[2]) * fx;
    let x2 = v[4] + (v[5] - v[4]) * fx;
    let x3 = v[6] + (v[7] - v[6]) * fx;
    let y0 = x0 + (x1 - x0) * fy;
    let y1 = x2 + (x3 - x2) * fy;
    y0 + (y1 - y0) * fz
}

impl Grid {
    /// ∫S dx dy da população de disco `p` no retângulo xy do nó (nível ≤ `CELL_LEVEL`, x, y).
    #[inline(always)]
    pub fn disk_area_p(&self, level: u8, x: u32, y: u32, p: usize) -> f64 {
        let sh = CELL_LEVEL - level;
        let (i0, j0) = ((x as usize) << sh, (y as usize) << sh);
        let n = 1usize << sh;
        (self.disk_sat[(j0 + n) * NV + i0 + n][p] - self.disk_sat[j0 * NV + i0 + n][p] - self.disk_sat[(j0 + n) * NV + i0][p] + self.disk_sat[j0 * NV + i0][p]).max(0.0)
    }
}

impl Grid {
    /// ∫ρ_p dV dos 8 filhos de `parent` (ordem de `NodeKey::children`), só para os grupos de
    /// populações pedidos (os demais ficam 0). Mesmos valores de [`Grid::node_integrals`], mas
    /// os discos saem de 4 integrais de área × 2 integrais em z.
    #[inline]
    pub fn child_integrals(&self, parent: NodeKey, disk: bool, bulge: bool, halo: bool) -> [[f64; N_POP]; 8] {
        let ch = parent.children();
        let mut w = [[0.0; N_POP]; 8];
        if disk {
            let area: [[f64; N_DISK]; 4] = std::array::from_fn(|q| self.disk_area_integrals(ch[q]));
            let zi = [self.disk_z_integrals(ch[0]), self.disk_z_integrals(ch[4])];
            for i in 0..8 {
                for p in 0..N_DISK {
                    w[i][p] = area[i & 3][p] * zi[i >> 2][p];
                }
            }
        }
        if bulge {
            for i in 0..8 {
                w[i][POP_BULGE] = self.bulge_integral(ch[i]);
            }
        }
        if halo {
            for i in 0..8 {
                w[i][POP_HALO] = self.halo_integral(ch[i]);
            }
        }
        w
    }

    /// Interpolante bilinear da população `p` nos 4 cantos (00, 10, 01, 11) do retângulo xy de um
    /// nó de nível ≥ `CELL_LEVEL`.
    #[inline]
    pub fn disk_corners_p(&self, k: NodeKey, p: usize) -> [f64; 4] {
        let sh = k.level - CELL_LEVEL;
        let inv = 1.0 / (1u32 << sh) as f64;
        let mask = (1u32 << sh) - 1;
        let (ci, cj) = ((k.x >> sh) as usize, (k.y >> sh) as usize);
        let (fx, fy) = ((k.x & mask) as f64 * inv, (k.y & mask) as f64 * inv);
        let (a, b, c, d) = (self.disk_vertex(ci, cj)[p] as f64, self.disk_vertex(ci + 1, cj)[p] as f64, self.disk_vertex(ci, cj + 1)[p] as f64, self.disk_vertex(ci + 1, cj + 1)[p] as f64);
        let at = |x: f64, y: f64| a * ((1.0 - x) * (1.0 - y)) + b * (x * (1.0 - y)) + c * ((1.0 - x) * y) + d * (x * y);
        [at(fx, fy), at(fx + inv, fy), at(fx, fy + inv), at(fx + inv, fy + inv)]
    }
}
