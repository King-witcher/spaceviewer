use bytemuck::{Pod, Zeroable};
use glam::DVec3;

use crate::frame::RSUN_PC;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum StarKind {
    #[default]
    MainSequence = 0,
    Subgiant = 1,
    Giant = 2,
    Supergiant = 3,
    WhiteDwarf = 4,
    BrownDwarf = 5,
}

/// Estrela no lado da CPU (precisão dupla na posição). A cor NÃO é guardada: deriva de `teff`
/// por uma LUT (`color::build_color_lut`), o que permite trocar o balanço de branco em tempo real.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Star {
    /// Posição de mundo (pc).
    pub pos: DVec3,
    /// Luminosidade visual em L☉V.
    pub lum_v: f32,
    /// Temperatura efetiva (K).
    pub teff: f32,
    /// Raio (R☉).
    pub radius_rsun: f32,
    pub kind: StarKind,
    /// Índice no catálogo real (`Star::PROCEDURAL` = procedural).
    pub catalog_index: u32,
}

impl Star {
    pub const PROCEDURAL: u32 = u32::MAX;

    pub fn abs_mag(&self) -> f64 {
        crate::photometry::abs_mag_from_lum_v(self.lum_v as f64)
    }

    pub fn radius_pc(&self) -> f64 {
        self.radius_rsun as f64 * RSUN_PC
    }

    /// Versão compacta para a GPU, com posição relativa a `origin` (centro do nó).
    pub fn to_gpu(&self, origin: DVec3) -> GpuStar {
        GpuStar::new((self.pos - origin).as_vec3().to_array(), self.lum_v, self.teff)
    }

    /// Versão exata para a lista "near", com posição relativa à câmera.
    pub fn to_near(&self, camera: DVec3) -> NearStar {
        NearStar {
            pos: (self.pos - camera).as_vec3().to_array(),
            lum_v: self.lum_v,
            radius_pc: self.radius_pc() as f32,
            teff: self.teff,
            _pad: [0.0; 2],
        }
    }
}

/// Estrela de chunk como enviada à GPU: 16 bytes.
/// `pos` é relativa à origem do chunk (centro do nó), em pc.
/// `packed`: bits 0..16 = código de luminosidade, bits 16..32 = código de temperatura.
///
/// Decodificação (GLSL):
/// ```glsl
/// float lum_v = exp2(float(packed & 0xFFFFu) * (1.0 / 1024.0) - 32.0);
/// float t     = float(packed >> 16) * (255.0 / 65535.0);   // coordenada na LUT de cor (256 entradas)
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuStar {
    pub pos: [f32; 3],
    pub packed: u32,
}

/// Passos por oitava e deslocamento do código de luminosidade (faixa 2^-32 .. 2^32 L☉V).
pub const LUM_CODE_STEPS: f32 = 1024.0;
pub const LUM_CODE_BIAS: f32 = 32.0;
/// Faixa (log) do código de temperatura.
pub const TEFF_CODE_MIN_K: f32 = 1000.0;
pub const TEFF_CODE_MAX_K: f32 = 64000.0;

pub fn lum_code(lum_v: f32) -> u16 {
    ((lum_v.max(1e-30).log2() + LUM_CODE_BIAS) * LUM_CODE_STEPS).round().clamp(0.0, 65535.0) as u16
}

pub fn lum_from_code(code: u16) -> f32 {
    (code as f32 / LUM_CODE_STEPS - LUM_CODE_BIAS).exp2()
}

pub fn teff_code(teff: f32) -> u16 {
    let f = (teff.max(1.0) / TEFF_CODE_MIN_K).log2() / (TEFF_CODE_MAX_K / TEFF_CODE_MIN_K).log2();
    (f * 65535.0).round().clamp(0.0, 65535.0) as u16
}

pub fn teff_from_code(code: u16) -> f32 {
    TEFF_CODE_MIN_K * (TEFF_CODE_MAX_K / TEFF_CODE_MIN_K).powf(code as f32 / 65535.0)
}

impl GpuStar {
    pub fn new(pos: [f32; 3], lum_v: f32, teff: f32) -> Self {
        GpuStar { pos, packed: lum_code(lum_v) as u32 | (teff_code(teff) as u32) << 16 }
    }
    pub fn lum_v(&self) -> f32 {
        lum_from_code(self.packed as u16)
    }
    pub fn teff(&self) -> f32 {
        teff_from_code((self.packed >> 16) as u16)
    }
}

/// Estrela próxima (lista "near"): 32 bytes, posição exata relativa à câmera atual.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct NearStar {
    pub pos: [f32; 3],
    pub lum_v: f32,
    pub radius_pc: f32,
    pub teff: f32,
    pub _pad: [f32; 2],
}

pub use crate::octree::NodeKey;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codes_roundtrip() {
        for &l in &[1e-8f32, 1e-3, 1.0, 37.5, 1e6] {
            let r = lum_from_code(lum_code(l));
            assert!((r / l - 1.0).abs() < 5e-4, "{l} -> {r}");
        }
        for &t in &[1500f32, 3000.0, 5772.0, 9900.0, 40000.0] {
            let r = teff_from_code(teff_code(t));
            assert!((r / t - 1.0).abs() < 1e-4, "{t} -> {r}");
        }
        assert_eq!(std::mem::size_of::<GpuStar>(), 16);
        assert_eq!(std::mem::size_of::<NearStar>(), 32);
    }
}
