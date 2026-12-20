//! Medidor de luz para a exposição automática: histograma de log2(Y) ponderado pelo centro.
//!
//! A fonte normal é o medidor do renderer (`RenderStats::meter`, alguns quadros atrasado e sem
//! bloquear). Enquanto ele não existir, ou no modo screenshot, usamos a leitura do alvo HDR
//! (`Renderer::request_hdr_readback`, que bloqueia até o quadro terminar) e montamos o mesmo
//! histograma na CPU com [`histogram_from_hdr`].

use sv_nav::LumHistogram;
use sv_render::HdrImage;

/// Faixa do histograma montado na CPU (log2 de Y linear, 1 = branco).
pub const CPU_LOG2_MIN: f32 = -16.0;
pub const CPU_LOG2_MAX: f32 = 16.0;

/// Peso de um pixel pela distância ao centro: 1 no centro, 0.25 nos cantos (ρ = distância ao
/// centro em frações da meia-diagonal).
fn center_weight(rho2: f32) -> f32 {
    1.0 - 0.75 * rho2.min(1.0)
}

/// Histograma de uma leitura HDR (RGBA f32, depois da exposição). Amostra 1 a cada `stride`
/// pixels em cada eixo.
pub fn histogram_from_hdr(img: &HdrImage, stride: u32) -> LumHistogram {
    let mut h = LumHistogram::new(CPU_LOG2_MIN, CPU_LOG2_MAX);
    let (w, ht) = (img.width.max(1), img.height.max(1));
    let (cx, cy) = (0.5 * w as f32, 0.5 * ht as f32);
    let inv_r2 = 1.0 / (cx * cx + cy * cy);
    let stride = stride.max(1);
    for y in (0..ht).step_by(stride as usize) {
        let dy = y as f32 + 0.5 - cy;
        let row = &img.data[(y * w * 4) as usize..((y + 1) * w * 4) as usize];
        for x in (0..w).step_by(stride as usize) {
            let p = &row[(x * 4) as usize..(x * 4 + 3) as usize];
            let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            let dx = x as f32 + 0.5 - cx;
            let wgt = center_weight((dx * dx + dy * dy) * inv_r2);
            h.add(lum, (wgt * 16.0).round() as u32);
        }
    }
    h
}

// PONTO DE LIGAÇÃO do medidor do renderer: quando `sv_render::RenderStats::meter`
// (`Option<LumMeter { bins: [u32; 64], log2_min, log2_max, frame }>`) existir, converter com
//
//     LumHistogram { bins: m.bins, log2_min: m.log2_min, log2_max: m.log2_max }
//
// e alimentar `AutoExposure::feed` com o `m_white` usado no quadro `m.frame` (ver
// `ExposureHistory` em main.rs). Ver `renderer_meter` em main.rs.
