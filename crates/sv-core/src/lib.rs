//! Tipos e convenções compartilhados por todos os crates do spaceviewer.
//!
//! Convenções globais (NÃO mudar sem atualizar todos os crates):
//! * Unidade de distância: parsec (pc). Posições de mundo em `f64` (`DVec3`).
//! * Referencial de mundo: galactocêntrico, eixos alinhados ao sistema galáctico
//!   heliocêntrico: +X do Sol para o centro galáctico (l=0), +Y para l=90°
//!   (sentido da rotação), +Z para o polo norte galáctico. O Sol fica em [`frame::SUN_POS`].
//! * Brilho: luminosidade visual (banda V) em unidades da luminosidade V do Sol
//!   (`lum_v = 10^(-0.4 (M_V - 4.83))`). Cor: derivada de `teff` por LUT, sRGB LINEAR com Y = 1.
//! * Irradiância: `lum_v / (4π d²)` em L☉V/pc². Ver [`photometry`].

pub mod color;
pub mod frame;
pub mod octree;
pub mod photometry;
pub mod stellar;
pub mod types;

pub use types::*;
