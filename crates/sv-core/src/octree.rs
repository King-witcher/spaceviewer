//! Octree galáctica com "bandas de luminosidade" por nível.
//!
//! NOTA: "nível" abaixo é o índice da BANDA de luminosidade (0..=MAX_LEVEL). O nível ESPACIAL de um
//! chunk é independente e escolhido pela exposição (ver `sv-galaxy::ChunkKey` e docs/DESIGN.md).
//!
//! O cubo raiz (nível 0) cobre [-ROOT_HALF, ROOT_HALF]³ pc centrado no centro galáctico.
//! Cada nível k guarda SÓ as estrelas cuja magnitude absoluta M_V cai na banda k:
//!   * nível 0:      M_V < BAND_M0
//!   * nível k ≥ 1:  BAND_M0 + (k-1)·BAND_W ≤ M_V < BAND_M0 + k·BAND_W
//!   * MAX_LEVEL também recebe tudo que for mais fraco.
//! Com BAND_W = 1.5 mag (≈ fator 4 em luminosidade) a distância de visibilidade cai
//! pela metade a cada nível, assim como o tamanho do nó: o número de nós carregados
//! por nível fica ~constante para uma magnitude limite fixa.

use glam::DVec3;

pub const ROOT_HALF: f64 = 32768.0;
pub const MAX_LEVEL: u8 = 18;
pub const BAND_M0: f64 = -7.0;
pub const BAND_W: f64 = 1.5;

pub fn band_level(m_v: f64) -> u8 {
    if m_v < BAND_M0 {
        0
    } else {
        (((m_v - BAND_M0) / BAND_W).floor() as i64 + 1).clamp(1, MAX_LEVEL as i64) as u8
    }
}

/// Magnitude absoluta mais brilhante da banda (para nível 0 retorna -12, limite prático).
pub fn band_bright_mag(level: u8) -> f64 {
    if level == 0 { -12.0 } else { BAND_M0 + (level as f64 - 1.0) * BAND_W }
}

/// Magnitude absoluta mais fraca da banda (para MAX_LEVEL retorna +25).
pub fn band_faint_mag(level: u8) -> f64 {
    if level >= MAX_LEVEL { 25.0 } else { BAND_M0 + level as f64 * BAND_W }
}

pub fn half_size(level: u8) -> f64 {
    ROOT_HALF / (1u64 << level) as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeKey {
    pub level: u8,
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl NodeKey {
    pub const ROOT: NodeKey = NodeKey { level: 0, x: 0, y: 0, z: 0 };

    pub fn half_size(&self) -> f64 {
        half_size(self.level)
    }

    pub fn center(&self) -> DVec3 {
        let s = 2.0 * self.half_size();
        DVec3::new(
            -ROOT_HALF + (self.x as f64 + 0.5) * s,
            -ROOT_HALF + (self.y as f64 + 0.5) * s,
            -ROOT_HALF + (self.z as f64 + 0.5) * s,
        )
    }

    pub fn box_min(&self) -> DVec3 {
        self.center() - DVec3::splat(self.half_size())
    }

    pub fn box_max(&self) -> DVec3 {
        self.center() + DVec3::splat(self.half_size())
    }

    /// Nó do nível `level` que contém `p` (None se fora do cubo raiz).
    pub fn containing(p: DVec3, level: u8) -> Option<NodeKey> {
        let n = (1u64 << level) as f64;
        let f = (p + DVec3::splat(ROOT_HALF)) / (2.0 * ROOT_HALF) * n;
        if f.min_element() < 0.0 || f.max_element() >= n {
            return None;
        }
        Some(NodeKey { level, x: f.x as u32, y: f.y as u32, z: f.z as u32 })
    }

    /// Distância de `p` até a caixa do nó (0 se dentro).
    pub fn distance_to(&self, p: DVec3) -> f64 {
        let d = (p - self.center()).abs() - DVec3::splat(self.half_size());
        d.max(DVec3::ZERO).length()
    }

    pub fn parent(&self) -> Option<NodeKey> {
        (self.level > 0).then(|| NodeKey { level: self.level - 1, x: self.x / 2, y: self.y / 2, z: self.z / 2 })
    }

    pub fn children(&self) -> [NodeKey; 8] {
        let l = self.level + 1;
        let (x, y, z) = (self.x * 2, self.y * 2, self.z * 2);
        std::array::from_fn(|i| NodeKey { level: l, x: x + (i as u32 & 1), y: y + ((i as u32 >> 1) & 1), z: z + ((i as u32 >> 2) & 1) })
    }

    /// Hash estável (independente de plataforma/versão) para semear geração determinística.
    pub fn seed(&self) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ self.level as u64;
        for v in [self.x as u64, self.y as u64, self.z as u64] {
            h ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(h << 6).wrapping_add(h >> 2);
            h = splitmix64(h);
        }
        h
    }
}

pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keys() {
        assert_eq!(band_level(-8.0), 0);
        assert_eq!(band_level(-7.0), 1);
        assert_eq!(band_level(4.83), 8);
        assert_eq!(band_level(40.0), MAX_LEVEL);
        let p = DVec3::new(-8178.0, 0.0, 20.8);
        let k = NodeKey::containing(p, 10).unwrap();
        assert!(k.distance_to(p) == 0.0);
        assert_eq!(k.parent().unwrap(), NodeKey::containing(p, 9).unwrap());
        assert!(k.parent().unwrap().children().contains(&k));
        assert_ne!(k.seed(), k.parent().unwrap().seed());
    }
}
