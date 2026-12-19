//! sv-render: renderizador Vulkan (ash puro) do spaceviewer.
//!
//! Contrato de renderização: `docs/DESIGN.md`, seção "Renderização de estrelas". Resumo:
//! alvo HDR em ponto flutuante (luz linear, blending aditivo, sem depth buffer); estrelas de chunk
//! num único buffer grande sub-alocado, desenhadas com um `vkCmdDrawIndirect` multi-draw por
//! pipeline (dados por draw num SSBO indexado por `gl_DrawID`); lista "near" (disco + PSF, blend
//! pré-multiplicado, de longe para perto); composição (tonemap, OETF sRGB, dither) + egui.
//!
//! Roteamento de cada [`StarDraw`] (decidido na CPU, por draw, com um limite superior do rastro
//! em pixels calculado a partir da rotação da câmera no obturador e de `|Δoffset| / min_dist`):
//!
//! | rastro máximo                         | estrelas pequenas            | prefixo brilhante (`bright_count`) |
//! |---------------------------------------|------------------------------|------------------------------------|
//! | < 0,5 px (ou motion blur desligado)   | pipeline de PONTOS (estático, no meio do obturador) | PASSE BRILHANTE |
//! | ≤ `Tuning::trail_point_max_px`        | PONTOS-COM-RASTRO (ponto quadrado cobrindo o rastro, kernel com rastro) | PASSE BRILHANTE |
//! | maior                                 | QUADS orientados (draw inteiro) | PASSE BRILHANTE                  |
//!
//! A classificação "vai ao passe brilhante?" (`needs_bright`: não cabe num ponto, recebe a PSF do
//! instrumento ou foi comprimida) é a mesma função GLSL (`shaders/common.glsl`, `precise`) em todos os
//! vertex shaders de chunks: pontos e quads recusam as do prefixo, o passe brilhante (núcleo do
//! [`Kernel`] + PSF do [`Instrument`], `shaders/fx.glsl`) as aceita. Uma estrela fora do prefixo
//! continua sendo desenhada como ponto (ponto de até `pointSizeRange` px, só o núcleo), então um
//! `bright_count` subestimado custa aparência e desempenho, nunca energia.
//!
//! Kernel ([`Kernel`], escolhido por quadro em [`FrameParams::kernel`]): cada shader de estrelas é
//! compilado nas duas formas (`build.rs`: sem define = Compact, `-DSV_GAUSSIAN` = Gaussian) e os
//! dois conjuntos de pipelines existem sempre; trocar de kernel não recria nada. Todo o kernel
//! mora em `shaders/common.glsl` atrás de uma interface única (`static_kernel`/`trail_kernel` no
//! vertex shader, `static_eval`/`trail_eval` no fragment shader) que recebe a energia RGB total da
//! estrela, calculada num único lugar (`star_energy`): um termo extra de energia por estrela
//! entra ali, sem tocar nos kernels.
//!
//! Uploads: `alloc_stars` copia os dados para um anel de staging persistentemente mapeado e a
//! cópia para o buffer grande é gravada no command buffer do próximo `render` (sem stall). Se o
//! orçamento de staging do quadro estourar, o resto fica numa fila e sobe nos quadros seguintes;
//! **draws que referenciam um range ainda não enviado são pulados** (ver [`Renderer::is_uploaded`]).
//!
//! O crate não depende de SDL nem de nenhuma biblioteca de janela: recebe as extensões de
//! instância e um closure que cria a surface.

mod gpu;
mod psf;
pub mod ranges;
mod sky;

pub use ash;
pub use egui;

use std::collections::{BTreeMap, VecDeque};
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::Ordering;

use anyhow::{anyhow, bail, Context, Result};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Mat3, Vec3};
use sv_core::{GpuStar, NearStar};

use gpu::{image_barrier, Buffer, Gpu, Image, MemKind, COLOR_LAYERS};
use ranges::RangeAllocator;

// ---------------------------------------------------------------------------------------------
// API pública
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrFormat {
    /// Padrão: a soma de milhares de estrelas fracas não estagna.
    Rgba32F,
    /// Só para benchmark (mantissa de 10 bits).
    Rgba16F,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tonemap {
    /// Corte por canal em 1.0, como um sensor real.
    Clip,
    /// Divide pelo maior canal quando passa de 1.0 (preserva o matiz).
    HuePreserve,
}

/// Forma do kernel das estrelas (escolhida por quadro; os pipelines dos dois modos existem sempre).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// "Enchimento compacto": por canal, a energia ocupa o mínimo de pixels sem passar de S —
    /// splat bilinear 2×2 enquanto couber, depois quadrado/disco uniforme em S com borda de 1 px.
    Compact,
    /// Perfil suave: gaussiana truncada (σ constante); saturada, platô em S + flanco gaussiano.
    Gaussian,
}

/// PSF do instrumento no passe brilhante (só o prefixo brilhante dos chunks e a lista near; ver
/// `shaders/fx.glsl`). Em todos os modos a energia de cada canal se conserva; a parte que vai para
/// raios/brilho difuso cresce só com o excesso sobre a saturação (`Tuning::fx_start`), então o
/// núcleo continua o do [`Kernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instrument {
    /// Só o núcleo do kernel (comportamento anterior).
    Compact,
    /// Câmera/telescópio: 4 picos de difração em cruz "+" presos aos eixos da câmera (cauda 1/r²,
    /// mais longos no vermelho) + halo fraco tipo Airy. Padrão.
    Telescope,
    /// Olho: coroa ciliar (agulhas radiais finas, fixas por estrela e presas à tela) + anel
    /// lenticular colorido (raio ∝ λ), segundo o modelo de ofuscamento de Spencer et al. (1995).
    Eye,
}

/// Compressão de faixa dinâmica das estrelas muito brilhantes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// Energia física (padrão).
    Faithful,
    /// Só no passe brilhante, com joelho K = `FrameParams::compression_knee`·S (canal mais forte; a
    /// cor não muda). A divisão núcleo / raios / difuso usa a energia FÍSICA; o núcleo é comprimido
    /// por C1(E) = K·(1 + ln(E/K)) e cada efeito por C2(E) = K·(1 + ln(E/K)/2)² (mais suave), então
    /// uma estrela muito brilhante vira um núcleo pequeno com raios longos cujo comprimento cresce
    /// com ln E. Não conserva energia; é determinística e monótona em E. Ver
    /// [`RenderStats::compressed_stars`] e `shaders/fx.glsl`.
    Compressed,
}

#[derive(Clone, Debug)]
pub struct RendererConfig {
    pub width: u32,
    pub height: u32,
    pub vsync: bool,
    /// Estrelas no buffer grande (16 bytes cada); padrão 32M = 512 MB.
    pub star_capacity: u32,
    pub hdr_format: HdrFormat,
    pub validation: bool,
}

impl Default for RendererConfig {
    fn default() -> Self {
        RendererConfig {
            width: 1280,
            height: 720,
            vsync: true,
            star_capacity: 32 << 20,
            hdr_format: HdrFormat::Rgba32F,
            validation: cfg!(debug_assertions),
        }
    }
}

/// Range de estrelas no buffer grande (unidades de estrela).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StarRange {
    pub first: u32,
    pub count: u32,
}

/// Um draw de chunk. `offset_*` = origem do chunk − câmera (pc), calculado em f64 pela CPU;
/// `*_open` = no instante de abertura do obturador (ignorado sem motion blur).
#[derive(Clone, Copy, Debug)]
pub struct StarDraw {
    pub first: u32,
    /// Prefixo (estrelas ordenadas por luminosidade decrescente) que pode passar do corte
    /// ([`FrameParams::e_cut_v`]; sem extinção: `lum_v · exposure_scale/(4π·min_dist²) ≥ e_cut_v`).
    pub count: u32,
    /// Prefixo que pode virar quad grande (ver [`Renderer::bright_energy_threshold`]).
    pub bright_count: u32,
    /// Distância mínima da câmera a qualquer estrela do draw (pc); limita o rastro do draw.
    pub min_dist: f32,
    pub offset_now: Vec3,
    pub offset_open: Vec3,
    /// Estrelas com |posição relativa à câmera no fechamento| < `near_radius` (pc) são
    /// descartadas pelo shader (o app as desenha pela lista near).
    pub near_radius: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameParams {
    /// Rotação mundo→câmera (câmera: +X direita, +Y cima, −Z frente) no fechamento do obturador.
    pub view_now: Mat3,
    /// Idem na abertura (t − dt/2).
    pub view_open: Mat3,
    pub fov_y: f32,
    /// `photometry::exposure_scale(m_white)`.
    pub exposure_scale: f32,
    /// σ₀ da PSF em pixels (≈ 0.6); o renderer soma 1/12 à variância.
    pub psf_sigma_px: f32,
    /// S: valor máximo de um pixel de estrela isolada, por canal (≈ 1). Acima disso a energia
    /// transborda para os pixels vizinhos conforme o [`Kernel`].
    pub saturation_level: f32,
    pub motion_blur: bool,
    pub tonemap: Tonemap,
    pub dither: bool,
    pub kernel: Kernel,
    /// Posição da câmera no fechamento do obturador (mundo, pc; f64 no app). Origem dos mapas do
    /// céu (extinção e luz não resolvida).
    pub camera_pos: DVec3,
    /// Magnitude limite: uma estrela é desenhada individualmente sse a sua magnitude aparente V
    /// (com extinção, se `dust`) ≤ `m_lim`; a luz de todas as outras é a luz não resolvida.
    pub m_lim: f32,
    /// Corte por estrela na GPU, em energia V: `exposure_scale · irradiance_from_apparent_mag(m_lim)`
    /// (ver [`cut_energy_v`]). Desenhada sse `lum_v · T_V · exposure_scale/(4πd²) ≥ e_cut_v`.
    /// Tem de ser coerente com `m_lim` (o renderer avisa no log se não for).
    pub e_cut_v: f32,
    /// Extinção pela poeira (campo A_V centrado na câmera): corte com a magnitude extinta e cor
    /// atenuada por canal, e luz não resolvida com absorção.
    pub dust: bool,
    /// Soma a luz não resolvida (exige [`Renderer::set_unresolved_table`]).
    pub unresolved: bool,
    /// Escala do passo da integração da luz não resolvida (1 = padrão do sv-galaxy; 0.5 = o
    /// dobro de passos, recomendado com poeira).
    pub unresolved_step_scale: f32,
    /// PSF do instrumento no passe brilhante (padrão: [`Instrument::Telescope`]).
    pub instrument: Instrument,
    /// Padrão: [`Compression::Faithful`].
    pub compression: Compression,
    /// Joelho da compressão, em unidades de `saturation_level` (energia do canal mais forte).
    pub compression_knee: f32,
}

/// Energia V de corte para `m_lim`: `exposure_scale · irradiance_from_apparent_mag(m_lim)`.
pub fn cut_energy_v(exposure_scale: f32, m_lim: f32) -> f32 {
    (exposure_scale as f64 * sv_core::photometry::irradiance_from_apparent_mag(m_lim as f64)) as f32
}

impl Default for FrameParams {
    /// Câmera no Sol olhando para −Z, m_branco = 3, m_lim = 12, sem poeira e sem luz não
    /// resolvida, kernel Compact, instrumento Telescope, sem compressão (joelho 64·S).
    fn default() -> Self {
        let exposure_scale = sv_core::photometry::exposure_scale(3.0) as f32;
        FrameParams {
            view_now: Mat3::IDENTITY,
            view_open: Mat3::IDENTITY,
            fov_y: 60f32.to_radians(),
            exposure_scale,
            psf_sigma_px: 0.6,
            saturation_level: 1.0,
            motion_blur: false,
            tonemap: Tonemap::Clip,
            dither: true,
            kernel: Kernel::Compact,
            camera_pos: sv_core::frame::SUN_POS,
            m_lim: 12.0,
            e_cut_v: cut_energy_v(exposure_scale, 12.0),
            dust: false,
            unresolved: false,
            unresolved_step_scale: 0.5,
            instrument: Instrument::Telescope,
            compression: Compression::Faithful,
            compression_knee: 64.0,
        }
    }
}

pub struct UiFrame {
    pub primitives: Vec<egui::ClippedPrimitive>,
    pub textures_delta: egui::TexturesDelta,
    pub pixels_per_point: f32,
}

/// Ajustes finos do kernel e do renderer (valores padrão = DESIGN.md).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    /// Kernel::Gaussian — `cut`: a gaussiana é truncada onde cairia abaixo disto.
    pub kernel_cut: f32,
    /// Kernel::Gaussian — abaixo disto: splat bilinear 2×2 puro.
    pub bilinear_lo: f32,
    /// Kernel::Gaussian — acima disto: gaussiana pura. Entre os dois: mistura linear.
    pub bilinear_hi: f32,
    /// Kernel::Compact — lado (px) do quadrado saturado em que ele começa a virar disco.
    pub compact_square_px: f32,
    /// Kernel::Compact — lado (px) a partir do qual a estrela saturada é só disco.
    pub compact_disc_px: f32,
    /// `R_POINT_MAX`: lado (px) acima do qual a estrela vai para o pipeline de quads.
    pub point_max_px: f32,
    /// Kernel::Gaussian — piso (px) do alcance do flanco gaussiano com rastro: nunca menor que o
    /// da mesma estrela sem rastro, até este valor.
    pub trail_min_radius_px: f32,
    /// Draws cujo rastro máximo (px) não passa disto vão para o pipeline de PONTOS-com-rastro
    /// (1 vértice por estrela, quadrado que cobre o rastro); acima, para os quads orientados.
    /// 0 desliga os pontos-com-rastro.
    pub trail_point_max_px: f32,
    /// Coeficiente linear de escurecimento de borda do disco das estrelas near.
    pub limb_darkening: f32,
    /// Depuração/benchmark: todo draw vai inteiro para o pipeline de quads.
    pub force_quads: bool,
    /// Bytes de estrelas enviados ao anel de staging por quadro, no máximo.
    pub upload_budget_bytes: u64,
    /// Campo de extinção: direções por lado do mapa octaédrico (N; ângulo médio ≈ 203°/N).
    pub ext_field_res: u32,
    /// Campo de extinção: fatias de profundidade (K).
    pub ext_field_slices: u32,
    /// Campo de extinção: passos de integração por fatia (além disso, onde há poeira o passo não passa
    /// de 32 pc + 1.5% da distância, para resolver o ruído da poeira).
    pub ext_field_substeps: u32,
    /// Luz não resolvida: texels por lado de cada face do cubemap perto da galáxia (F; ângulo ≈ 90°/F).
    pub unresolved_res: u32,
    /// Luz não resolvida: teto de F (a resolução cresce com a distância da câmera ao disco, F ∝ d_ref
    /// além de 16 kpc, para a galáxia vista de fora não ficar borrada; 2048 = 2×200 MB a 100 kpc).
    pub unresolved_res_max: u32,
    /// Luz não resolvida: teto de passos por raio (`max_steps` de `gm_unresolved_radiance`).
    pub unresolved_max_steps: u32,
    /// Mínimo de quadros por montagem dos mapas do céu (a montagem é dividida em faixas de linhas;
    /// com sky_budget_ms pode levar mais quadros).
    pub sky_update_frames: u32,
    /// Montagens acumuladas (jitter diferente, média) da luz não resolvida com a câmera parada;
    /// depois disso o mapa para de ser refeito.
    pub unresolved_accum_max: u32,
    /// Fração de `d_ref` (distância da câmera ao disco galáctico, ≥ 100 pc) que a câmera precisa
    /// andar para a luz não resolvida recomeçar do zero em vez de acumular.
    pub sky_move_frac: f32,
    /// Orçamento de GPU (ms por quadro) das montagens não urgentes do campo de extinção + cubemap
    /// (custo por linha estimado pelos timestamps). Montagens urgentes ignoram o orçamento.
    pub sky_budget_ms: f32,
    /// Passe brilhante: E0 = `fx_start`·S (E = canal mais forte). Olho (`shaders/fx.glsl`): fração
    /// dos efeitos = `fração · max(0, 1 − E0/E)`. Telescópio (`shaders/psf.glsl`): a PSF entra em
    /// E0 e se mistura com o kernel compacto até 4·E0.
    pub fx_start: f32,
    /// Olho: truncamento das agulhas/anel onde o pixel cairia abaixo de `fx_cut`·S (renormalizado).
    pub fx_cut: f32,
    /// Visibilidade: um efeito cujo pixel mais claro fica abaixo de `fx_visible`·S não é desenhado
    /// (a energia fica no núcleo). Olho: a estrela só entra no passe brilhante quando algum efeito
    /// fica visível. Telescópio: também é o truncamento dos anéis/picos/halo da PSF (a energia
    /// truncada volta ao centro, a soma no sensor continua exata).
    pub fx_visible: f32,
    /// Alcance máximo (px) de raios e halo.
    pub fx_max_px: f32,
    /// Telescópio: FWHM do núcleo da PSF (px, canal G). A PSF é definida em pixels de tela
    /// (câmera de f/número fixo), independente do FOV; o HST amostrado em Nyquist daria ~2 px.
    pub psf_fwhm_px: f32,
    /// Telescópio: ângulo das hastes da aranha / dos picos de difração (graus, anti-horário na tela;
    /// 45 = "X", 0 = "+").
    pub psf_spike_angle_deg: f32,
    /// Telescópio: fração da energia (em 550 nm, ∝ λ⁻²) no halo de espalhamento do espelho.
    pub psf_halo_fraction: f32,
    /// Olho: fração na coroa ciliar (agulhas).
    pub eye_corona_fraction: f32,
    /// Olho: nº de agulhas (par; vêm em pares opostos).
    pub eye_needles: u32,
    /// Olho: escala r0 do perfil 1/(θ + θ0)² das agulhas (graus; Spencer et al.: 0.02°), ≥ 1 px.
    pub eye_r0_deg: f32,
    /// Olho: fração no anel lenticular.
    pub eye_ring_fraction: f32,
    /// Olho: raio do anel lenticular em 549 nm (graus).
    pub eye_ring_deg: f32,
    /// Olho: largura (σ) do anel relativa ao raio.
    pub eye_ring_width: f32,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            kernel_cut: 2e-5,
            bilinear_lo: 5e-4,
            bilinear_hi: 2e-3,
            compact_square_px: 2.0,
            compact_disc_px: 4.0,
            point_max_px: 32.0,
            trail_min_radius_px: 2.0,
            trail_point_max_px: 12.0,
            limb_darkening: 0.6,
            force_quads: false,
            upload_budget_bytes: 16 << 20,
            ext_field_res: 384,
            ext_field_slices: 128,
            ext_field_substeps: 1,
            unresolved_res: 256,
            unresolved_res_max: 2048,
            sky_budget_ms: 1.0,
            unresolved_max_steps: 512,
            sky_update_frames: 8,
            unresolved_accum_max: 16,
            sky_move_frac: 0.01,
            fx_start: 1.0,
            fx_cut: 3e-4,
            fx_visible: 1e-3,
            fx_max_px: 4096.0,
            psf_fwhm_px: 1.3,
            psf_spike_angle_deg: 45.0,
            psf_halo_fraction: 0.06,
            eye_corona_fraction: 0.15,
            eye_needles: 16,
            eye_r0_deg: 0.02,
            eye_ring_fraction: 0.03,
            eye_ring_deg: 3.0,
            eye_ring_width: 0.12,
        }
    }
}

impl Tuning {
    fn psf(&self) -> psf::PsfParams {
        psf::PsfParams { fwhm_px: self.psf_fwhm_px, angle_deg: self.psf_spike_angle_deg, halo_fraction: self.psf_halo_fraction }
    }

    fn sky(&self) -> sky::SkyTuning {
        sky::SkyTuning {
            field_res: self.ext_field_res,
            field_slices: self.ext_field_slices,
            field_substeps: self.ext_field_substeps,
            cube_res: self.unresolved_res,
            cube_res_max: self.unresolved_res_max,
            max_steps: self.unresolved_max_steps,
            update_frames: self.sky_update_frames,
            accum_max: self.unresolved_accum_max,
            move_frac: self.sky_move_frac,
            budget_ms: self.sky_budget_ms,
        }
    }
}

/// Estatísticas do renderer. Os tempos de GPU vêm de timestamp queries e se referem ao quadro
/// concluído mais recente (2 quadros atrás); as contagens, ao último `render`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub frame: u64,
    pub gpu_upload_ms: f32,
    pub gpu_points_ms: f32,
    /// Pontos-com-rastro (draws com rastro curto, só com motion blur).
    pub gpu_trail_points_ms: f32,
    pub gpu_quads_ms: f32,
    /// Passe brilhante (prefixo brilhante dos chunks: núcleo + PSF do instrumento).
    pub gpu_bright_ms: f32,
    /// Parte de `gpu_bright_ms` gasta na seleção (compute sobre os prefixos).
    pub gpu_bright_cull_ms: f32,
    pub gpu_near_ms: f32,
    pub gpu_composite_ms: f32,
    /// Montagem (parcial) do campo de extinção neste quadro.
    pub gpu_ext_field_ms: f32,
    /// Montagem (parcial) do cubemap da luz não resolvida neste quadro.
    pub gpu_unresolved_build_ms: f32,
    /// Passe de tela cheia da luz não resolvida (inclui a barreira/limpeza do alvo HDR).
    pub gpu_unresolved_draw_ms: f32,
    pub gpu_total_ms: f32,
    /// Linhas dos mapas montadas no último quadro (campo: de N + 2; cubemap: de 6F).
    pub ext_field_rows: u32,
    pub unresolved_rows: u32,
    /// Montagem urgente (inteira no quadro) no último quadro.
    pub ext_field_urgent: bool,
    pub unresolved_urgent: bool,
    /// Idade do campo de extinção em uso: quadros desde o início da montagem (câmera congelada).
    pub ext_field_age_frames: u64,
    /// Idade do cubemap de luz não resolvida em uso: quadros e ms desde o congelamento da câmera.
    pub unresolved_age_frames: u64,
    pub unresolved_age_ms: f32,
    /// Montagens acumuladas no cubemap em uso.
    pub unresolved_accum: u32,
    /// Memória dos mapas do céu (campo ×2, cubemap ×2, tabela).
    pub sky_bytes: u64,
    /// Lado F atual do cubemap da luz não resolvida (adaptativo, ver Tuning::unresolved_res_max).
    pub unresolved_res_now: u32,
    /// Tempo de CPU do último `render` (ms), incluindo a espera pelo quadro N−2 e o present.
    pub cpu_render_ms: f32,
    pub point_draws: u32,
    pub trail_point_draws: u32,
    pub quad_draws: u32,
    /// Draws (prefixos brilhantes) submetidos ao passe brilhante.
    pub bright_draws: u32,
    /// Estrelas (instâncias) submetidas ao passe brilhante (as que não precisam são descartadas no VS).
    pub bright_stars: u64,
    /// Estrelas que o passe brilhante de fato desenhou (aceitas pela seleção) no quadro concluído mais
    /// recente (2 quadros atrás).
    pub bright_drawn: u32,
    /// Estrelas desenhadas com a energia comprimida ([`Compression::Compressed`]) no quadro concluído
    /// mais recente (2 quadros atrás; passe brilhante + near, estrelas com o centro na tela). 0 com
    /// [`Compression::Faithful`]: o HUD pode mostrar "comprimido" quando > 0.
    pub compressed_stars: u32,
    /// Draws pulados porque o range ainda não tinha sido enviado.
    pub skipped_draws: u32,
    /// Estrelas (vértices) submetidas ao pipeline de pontos.
    pub point_stars: u64,
    /// Estrelas (vértices) submetidas ao pipeline de pontos-com-rastro.
    pub trail_point_stars: u64,
    /// Estrelas (instâncias) submetidas ao pipeline de quads.
    pub quad_stars: u64,
    pub near_stars: u32,
    pub stars_allocated: u32,
    pub star_capacity: u32,
    pub largest_free_range: u32,
    pub pending_upload_stars: u64,
    pub uploaded_bytes: u64,
    pub star_buffer_bytes: u64,
    pub staging_bytes: u64,
    pub hdr_target_bytes: u64,
    pub frame_buffers_bytes: u64,
    /// Total alocado por este crate com vkAllocateMemory (sem swapchain nem egui).
    pub gpu_memory_bytes: u64,
}

/// Conteúdo do alvo HDR (RGBA f32, linhas de cima para baixo). O canal alfa não tem significado.
pub struct HdrImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
}

// ---------------------------------------------------------------------------------------------
// Tipos internos
// ---------------------------------------------------------------------------------------------

const FRAMES: usize = 2;
const SWAP_FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;
/// Timestamps: 0 início, 1 uploads, 7 campo de extinção, 8 luz não resolvida (compute),
/// 9 luz não resolvida (tela cheia), 2 pontos, 6 pontos-com-rastro, 3 quads, 10 passe brilhante,
/// 4 near, 5 composição; 11–12 seleção do passe brilhante (compute, entre 8 e 9).
const QUERY_COUNT: u32 = 13;
const STAGING_BYTES: u64 = 64 << 20;
const STAR_BYTES: u64 = std::mem::size_of::<GpuStar>() as u64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUbo {
    view_now: [[f32; 4]; 3],
    view_open: [[f32; 4]; 3],
    view_mid: [[f32; 4]; 3],
    proj: [f32; 4],
    inv_half: [f32; 4],
    photo: [f32; 4],
    kern: [f32; 4],
    near: [f32; 4],
    comp: [f32; 4],
    sky: [[f32; 4]; 3],
    fx: [[f32; 4]; 4],
    psf: [[f32; 4]; 6],
    psf_tab: [[f32; 4]; 4 * psf::PSF_TAB],
    lut: [[f32; 4]; 256],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PerDraw {
    a: [f32; 4],
    b: [f32; 4],
}

/// Draw do passe brilhante (shaders/star_bright*.vert|comp): `PerDraw` + (primeira estrela, nº do prefixo,
/// início na numeração global das estrelas dos prefixos, 0).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrightDraw {
    a: [f32; 4],
    b: [f32; 4],
    c: [u32; 4],
}

/// Comandos indiretos do passe brilhante (núcleos; raios/braços) + parâmetros da seleção
/// (star_bright_cull.comp).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrightCmd {
    core: [u32; 4],
    arms: [u32; 4],
    total: u32,
    n_draws: u32,
    capacity: u32,
    pad: u32,
}

struct FrameSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    acquire_sem: vk::Semaphore,
    query_pool: vk::QueryPool,
    queries_valid: bool,
    /// Linhas de montagem (campo, cubemap) gravadas neste slot (para o custo por linha).
    sky_rows: (u32, u32),
    set: vk::DescriptorSet,
    ubo: Buffer,
    draw_capacity: u32,
    point_indirect: Buffer,
    trail_indirect: Buffer,
    quad_indirect: Buffer,
    point_draws: Buffer,
    trail_draws: Buffer,
    quad_draws: Buffer,
    /// BrightCmd (comando indireto + contagem da seleção).
    bright_cmd: Buffer,
    bright_draws: Buffer,
    /// Lista compacta (estrela, draw) das estrelas aceitas pela seleção (memória da GPU).
    bright_list: Buffer,
    bright_list_capacity: u32,
    /// Contador de estrelas comprimidas (escrito pelos fragment shaders, lido em collect_slot).
    fx_counter: Buffer,
    near_capacity: u32,
    near: Buffer,
    /// Cabeça do anel de staging quando este slot foi submetido (vira a cauda quando concluir).
    staging_head: u64,
    egui_free: Vec<egui::TextureId>,
}

struct Targets {
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    present_sems: Vec<vk::Semaphore>,
    extent: vk::Extent2D,
    can_screenshot: bool,
    hdr: Image,
}

struct PendingUpload {
    range: StarRange,
    data: Vec<GpuStar>,
    done: u32,
}

type EguiRenderer = egui_ash_renderer::Renderer<egui_ash_renderer::allocator::DefaultAllocator>;

pub struct Renderer {
    gpu: Gpu,
    cfg: RendererConfig,
    tuning: Tuning,
    hdr_vk_format: vk::Format,

    cmd_pool: vk::CommandPool,
    egui_pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    star_set_layout: vk::DescriptorSetLayout,
    comp_set_layout: vk::DescriptorSetLayout,
    star_layout: vk::PipelineLayout,
    comp_layout: vk::PipelineLayout,
    /// Pipelines de estrelas por kernel: [Compact, Gaussian].
    point_pipeline: [vk::Pipeline; 2],
    trail_pipeline: [vk::Pipeline; 2],
    quad_pipeline: [vk::Pipeline; 2],
    bright_pipeline: [vk::Pipeline; 2],
    /// Seleção do passe brilhante (compute, star_bright_cull.comp).
    bright_cull_pipeline: [vk::Pipeline; 2],
    near_pipeline: [vk::Pipeline; 2],
    comp_pipeline: vk::Pipeline,
    comp_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    /// PSF do modo telescópio (CPU) e a textura dela (binding 9, filtro linear).
    psf: psf::Psf,
    psf_image: Image,
    psf_sampler: vk::Sampler,
    egui: Option<EguiRenderer>,

    targets: Targets,
    requested_extent: (u32, u32),
    swapchain_dirty: bool,

    slots: Vec<FrameSlot>,
    frame: u64,

    // Buffer grande de estrelas + uploads.
    star_buffer: Buffer,
    ranges: RangeAllocator,
    staging: Buffer,
    staging_head: u64,
    staging_tail: u64,
    staged_this_frame: u64,
    copies: Vec<vk::BufferCopy>,
    pending: VecDeque<PendingUpload>,
    pending_map: BTreeMap<u32, u32>,
    pending_stars: u64,
    deferred_frees: VecDeque<(u64, StarRange)>,

    lut: [[f32; 4]; 256],
    lut_max_channel: f32,
    near_order: Vec<(f32, u32)>,

    sky: sky::Sky,
    warned_cut: bool,

    screenshot_path: Option<PathBuf>,
    screenshot_buf: Buffer,
    hdr_readback_requested: bool,
    hdr_readback_buf: Buffer,
    hdr_readback: Option<HdrImage>,

    stats: RenderStats,
}

// ---------------------------------------------------------------------------------------------
// Implementação
// ---------------------------------------------------------------------------------------------

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

/// As duas variantes de um shader de estrelas: [Compact, Gaussian] (ver build.rs).
macro_rules! star_shader {
    ($name:literal) => {
        [
            &include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))[..],
            &include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".gauss.spv"))[..],
        ]
    };
}

/// erf (Abramowitz & Stegun 7.1.26, erro < 1.5e-7), x ≥ 0.
fn erf_approx(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * x);
    1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp()
}

/// `sky_hash` de shaders/sky.glsl.
fn sky_hash(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

/// Σ dos pesos das agulhas do modo olho (tabela fixa de fx_ray_params em fx.glsl).
fn eye_weight_sum(half_n: u32) -> f32 {
    (0..half_n.max(1))
        .map(|i| {
            let u = (sky_hash(i.wrapping_mul(0x9E3779B9).wrapping_add(0x51ED270B)) >> 8) as f32 * (1.0 / 16777216.0);
            0.15 + 1.85 * u * u * u
        })
        .sum()
}

/// (N, c) do anel do modo olho no canal azul: a mesma conta de `fx_ring_shape` (fx.glsl).
fn ring_norm_blue(glow: f32, ring_w: f32, max_px: f32) -> (f32, f32) {
    use std::f32::consts::PI;
    const K: f32 = 3.5;
    let erf = |x: f32| if x < 0.0 { -erf_approx(-x) } else { erf_approx(x) };
    let r = (glow * (464.3 / 549.1)).min(max_px);
    let sg = (ring_w * r).max(1.5);
    let c = (-0.5 * K * K).exp();
    let r1 = (r - K * sg).max(0.0);
    let r2 = r + K * sg;
    let i2s = 1.0 / (2.0 * sg * sg);
    let g1 = (-(r1 - r) * (r1 - r) * i2s).exp();
    let g2 = (-(r2 - r) * (r2 - r) * i2s).exp();
    let erfd = erf((r2 - r) / (sg * std::f32::consts::SQRT_2)) - erf((r1 - r) / (sg * std::f32::consts::SQRT_2));
    let n = 2.0 * PI * (sg * sg * (g1 - g2) + r * sg * 1.253_314_1 * erfd) - c * PI * (r2 * r2 - r1 * r1);
    (n, c)
}

fn mat3_cols(m: &Mat3) -> [[f32; 4]; 3] {
    [m.x_axis.extend(0.0).to_array(), m.y_axis.extend(0.0).to_array(), m.z_axis.extend(0.0).to_array()]
}

impl Renderer {
    pub fn new(
        cfg: RendererConfig,
        instance_extensions: &[CString],
        create_surface: impl FnOnce(&ash::Entry, &ash::Instance) -> Result<vk::SurfaceKHR>,
    ) -> Result<Self> {
        let gpu = Gpu::new(cfg.validation, instance_extensions, create_surface)?;
        let d = &gpu.device;
        unsafe {
            let hdr_vk_format = match cfg.hdr_format {
                HdrFormat::Rgba32F => vk::Format::R32G32B32A32_SFLOAT,
                HdrFormat::Rgba16F => vk::Format::R16G16B16A16_SFLOAT,
            };
            let fp = gpu.instance.get_physical_device_format_properties(gpu.pdev, hdr_vk_format);
            if !fp.optimal_tiling_features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND) {
                bail!("{hdr_vk_format:?} não suporta blending como color attachment nesta GPU");
            }

            let cmd_pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let egui_pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;

            // Layouts de descritores.
            let star_bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX),
                // Draws do passe brilhante.
                vk::DescriptorSetLayoutBinding::default()
                    .binding(4)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE),
                // Contador de estrelas comprimidas.
                vk::DescriptorSetLayoutBinding::default()
                    .binding(5)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                // Buffer grande de estrelas (seleção e VS do passe brilhante).
                vk::DescriptorSetLayoutBinding::default()
                    .binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE),
                // Comando indireto do passe brilhante (escrito pela seleção).
                vk::DescriptorSetLayoutBinding::default()
                    .binding(7)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                // Lista compacta do passe brilhante.
                vk::DescriptorSetLayoutBinding::default()
                    .binding(8)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE),
                // PSF do modo telescópio.
                vk::DescriptorSetLayoutBinding::default()
                    .binding(9)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE),
            ];
            let star_set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&star_bindings),
                None,
            )?;
            let comp_bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let comp_set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&comp_bindings),
                None,
            )?;
            let pool_sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: FRAMES as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 8 * FRAMES as u32 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: 1 + FRAMES as u32 },
            ];
            let desc_pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(FRAMES as u32 + 1).pool_sizes(&pool_sizes),
                None,
            )?;
            let star_layouts = [star_set_layout];
            let sky = sky::Sky::new(&gpu, hdr_vk_format)?;
            // set 0: UBO + SSBOs por quadro; set 1: campo de extinção (frente).
            let star_pl_sets = [star_set_layout, sky.field_sample_layout];
            let star_layout =
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&star_pl_sets), None)?;
            let comp_layouts = [comp_set_layout];
            let push = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::FRAGMENT, offset: 0, size: 12 }];
            let comp_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&comp_layouts).push_constant_ranges(&push),
                None,
            )?;

            // Pipelines.
            let star_attrs = [
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32_UINT, offset: 12 },
            ];
            let rgb = vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B;
            let additive = Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE));
            let per_vertex = [vk::VertexInputBindingDescription { binding: 0, stride: 16, input_rate: vk::VertexInputRate::VERTEX }];
            let per_instance = [vk::VertexInputBindingDescription { binding: 0, stride: 16, input_rate: vk::VertexInputRate::INSTANCE }];
            let mut point_pipeline = [vk::Pipeline::null(); 2];
            let mut trail_pipeline = [vk::Pipeline::null(); 2];
            let mut quad_pipeline = [vk::Pipeline::null(); 2];
            let mut near_pipeline = [vk::Pipeline::null(); 2];
            let point_vs = star_shader!("star_point.vert");
            let point_fs = star_shader!("star_point.frag");
            let trail_vs = star_shader!("star_trail.vert");
            let quad_vs = star_shader!("star_quad.vert");
            let quad_fs = star_shader!("star_quad.frag");
            let near_vs = star_shader!("near.vert");
            let near_fs = star_shader!("near.frag");
            let bright_vs = star_shader!("star_bright.vert");
            let bright_fs = star_shader!("star_bright.frag");
            let bright_cs = star_shader!("star_bright_cull.comp");
            let mut bright_pipeline = [vk::Pipeline::null(); 2];
            let mut bright_cull_pipeline = [vk::Pipeline::null(); 2];
            for k in 0..2 {
                bright_cull_pipeline[k] = gpu.create_compute_pipeline(star_layout, bright_cs[k])?;
                // Sem atributos de vértice: o VS lê a estrela da lista compacta.
                bright_pipeline[k] = gpu.create_pipeline(
                    star_layout,
                    bright_vs[k],
                    bright_fs[k],
                    &[],
                    &[],
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    additive,
                    rgb,
                    hdr_vk_format,
                )?;
            }
            for k in 0..2 {
                point_pipeline[k] = gpu.create_pipeline(
                    star_layout,
                    point_vs[k],
                    point_fs[k],
                    &per_vertex,
                    &star_attrs,
                    vk::PrimitiveTopology::POINT_LIST,
                    additive,
                    rgb,
                    hdr_vk_format,
                )?;
                trail_pipeline[k] = gpu.create_pipeline(
                    star_layout,
                    trail_vs[k],
                    quad_fs[k],
                    &per_vertex,
                    &star_attrs,
                    vk::PrimitiveTopology::POINT_LIST,
                    additive,
                    rgb,
                    hdr_vk_format,
                )?;
                quad_pipeline[k] = gpu.create_pipeline(
                    star_layout,
                    quad_vs[k],
                    quad_fs[k],
                    &per_instance,
                    &star_attrs,
                    vk::PrimitiveTopology::TRIANGLE_STRIP,
                    additive,
                    rgb,
                    hdr_vk_format,
                )?;
            }
            let near_attrs = [
                vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
                vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R32_SFLOAT, offset: 12 },
                vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32_SFLOAT, offset: 16 },
                vk::VertexInputAttributeDescription { location: 3, binding: 0, format: vk::Format::R32_SFLOAT, offset: 20 },
            ];
            for k in 0..2 {
                near_pipeline[k] = gpu.create_pipeline(
                    star_layout,
                    near_vs[k],
                    near_fs[k],
                    &[vk::VertexInputBindingDescription { binding: 0, stride: 32, input_rate: vk::VertexInputRate::INSTANCE }],
                    &near_attrs,
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA)),
                    rgb,
                    hdr_vk_format,
                )?;
            }
            let comp_pipeline = gpu.create_pipeline(
                comp_layout,
                shader!("composite.vert"),
                shader!("composite.frag"),
                &[],
                &[],
                vk::PrimitiveTopology::TRIANGLE_LIST,
                None,
                vk::ColorComponentFlags::RGBA,
                SWAP_FORMAT,
            )?;

            let sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            let comp_set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&comp_layouts),
            )?[0];

            let egui = EguiRenderer::with_default_allocator(
                &gpu.instance,
                gpu.pdev,
                gpu.device.clone(),
                egui_ash_renderer::RenderMode::DynamicRendering(egui_ash_renderer::DynamicRendering {
                    color_attachment_format: SWAP_FORMAT,
                    depth_attachment_format: None,
                    stencil_attachment_format: None,
                }),
                egui_ash_renderer::Options { in_flight_frames: FRAMES, srgb_framebuffer: false, ..Default::default() },
            )
            .map_err(|e| anyhow!("egui-ash-renderer: {e}"))?;

            // Slots de quadro.
            let cmds = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(FRAMES as u32),
            )?;
            let mut slots = Vec::with_capacity(FRAMES);
            for &cmd in &cmds {
                let set = d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&star_layouts),
                )?[0];
                let ubo = gpu.create_buffer(
                    std::mem::size_of::<FrameUbo>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    MemKind::Dynamic,
                )?;
                let mut slot = FrameSlot {
                    cmd,
                    fence: d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)?,
                    acquire_sem: d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?,
                    query_pool: d.create_query_pool(
                        &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERY_COUNT),
                        None,
                    )?,
                    queries_valid: false,
                    sky_rows: (0, 0),
                    set,
                    ubo,
                    draw_capacity: 0,
                    point_indirect: Buffer::null(),
                    trail_indirect: Buffer::null(),
                    quad_indirect: Buffer::null(),
                    point_draws: Buffer::null(),
                    trail_draws: Buffer::null(),
                    quad_draws: Buffer::null(),
                    bright_cmd: Buffer::null(),
                    bright_draws: Buffer::null(),
                    bright_list: Buffer::null(),
                    bright_list_capacity: 0,
                    fx_counter: Buffer::null(),
                    near_capacity: 0,
                    near: Buffer::null(),
                    staging_head: 0,
                    egui_free: Vec::new(),
                };
                let ubo_info = [vk::DescriptorBufferInfo { buffer: slot.ubo.buffer, offset: 0, range: vk::WHOLE_SIZE }];
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                        .buffer_info(&ubo_info)],
                    &[],
                );
                slot.fx_counter = gpu.create_buffer(
                    16,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                    MemKind::Readback,
                )?;
                let fxc_info = [vk::DescriptorBufferInfo { buffer: slot.fx_counter.buffer, offset: 0, range: vk::WHOLE_SIZE }];
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&fxc_info)],
                    &[],
                );
                slot.bright_cmd = gpu.create_buffer(
                    std::mem::size_of::<BrightCmd>() as u64,
                    vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
                    MemKind::Dynamic,
                )?;
                let cmd_info = [vk::DescriptorBufferInfo { buffer: slot.bright_cmd.buffer, offset: 0, range: vk::WHOLE_SIZE }];
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(7)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&cmd_info)],
                    &[],
                );
                Self::grow_draw_buffers(&gpu, &mut slot, 16384)?;
                Self::grow_near_buffer(&gpu, &mut slot, 4096)?;
                Self::grow_bright_list(&gpu, &mut slot, 1 << 16)?;
                slots.push(slot);
            }

            // Buffer grande e staging.
            let star_buffer = gpu
                .create_buffer(
                    cfg.star_capacity as u64 * STAR_BYTES,
                    vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
                    MemKind::Device,
                )
                .context("buffer de estrelas")?;
            let staging = gpu.create_buffer(STAGING_BYTES, vk::BufferUsageFlags::TRANSFER_SRC, MemKind::Staging)?;
            let star_info = [vk::DescriptorBufferInfo { buffer: star_buffer.buffer, offset: 0, range: vk::WHOLE_SIZE }];
            for slot in &slots {
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(6)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&star_info)],
                    &[],
                );
            }

            // PSF do modo telescópio (textura, binding 9).
            let psf_sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(0.0),
                None,
            )?;
            let psf = psf::Psf::build(Tuning::default().psf());
            let psf_image = Self::upload_psf(&gpu, cmd_pool, &psf)?;
            Self::write_psf_sets(&gpu, &slots, psf_image.view, psf_sampler);

            log::info!(
                "pointSizeRange = [{}, {}], granularidade {}, pontos recortados pelo centro: {}, timestampPeriod {} ns",
                gpu.limits.point_size_range[0],
                gpu.limits.point_size_range[1],
                gpu.limits.point_size_granularity,
                gpu.points_clipped_by_center,
                gpu.limits.timestamp_period
            );
            log::info!(
                "memória: buffers por quadro {:?}; staging {:?}; readback {:?}",
                gpu.memory_flags_for(MemKind::Dynamic),
                gpu.memory_flags_for(MemKind::Staging),
                gpu.memory_flags_for(MemKind::Readback)
            );

            let lut = sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K);
            let mut r = Renderer {
                ranges: RangeAllocator::new(cfg.star_capacity),
                requested_extent: (cfg.width, cfg.height),
                gpu,
                cfg,
                tuning: Tuning::default(),
                hdr_vk_format,
                cmd_pool,
                egui_pool,
                desc_pool,
                star_set_layout,
                comp_set_layout,
                star_layout,
                comp_layout,
                point_pipeline,
                trail_pipeline,
                quad_pipeline,
                bright_pipeline,
                bright_cull_pipeline,
                near_pipeline,
                comp_pipeline,
                comp_set,
                sampler,
                egui: Some(egui),
                targets: Targets {
                    swapchain: vk::SwapchainKHR::null(),
                    images: Vec::new(),
                    views: Vec::new(),
                    present_sems: Vec::new(),
                    extent: vk::Extent2D::default(),
                    can_screenshot: false,
                    hdr: Image { image: vk::Image::null(), memory: vk::DeviceMemory::null(), view: vk::ImageView::null(), bytes: 0 },
                },
                swapchain_dirty: true,
                slots,
                frame: 0,
                star_buffer,
                staging,
                staging_head: 0,
                staging_tail: 0,
                staged_this_frame: 0,
                copies: Vec::with_capacity(1024),
                pending: VecDeque::new(),
                pending_map: BTreeMap::new(),
                pending_stars: 0,
                deferred_frees: VecDeque::new(),
                lut,
                lut_max_channel: 1.0,
                near_order: Vec::with_capacity(4096),
                sky,
                warned_cut: false,
                psf,
                psf_image,
                psf_sampler,
                screenshot_path: None,
                screenshot_buf: Buffer::null(),
                hdr_readback_requested: false,
                hdr_readback_buf: Buffer::null(),
                hdr_readback: None,
                stats: RenderStats::default(),
            };
            r.set_color_lut(&lut);
            r.recreate_targets()?;
            r.sky.ensure_res(&r.gpu, r.cmd_pool, &r.tuning.sky(), None)?;
            Ok(r)
        }
    }

    fn grow_draw_buffers(gpu: &Gpu, slot: &mut FrameSlot, capacity: u32) -> Result<()> {
        let cap = capacity.next_power_of_two() as u64;
        for b in [
            &mut slot.point_indirect,
            &mut slot.trail_indirect,
            &mut slot.quad_indirect,
            &mut slot.point_draws,
            &mut slot.trail_draws,
            &mut slot.quad_draws,
            &mut slot.bright_draws,
        ] {
            gpu.destroy_buffer(b);
        }
        let ind = std::mem::size_of::<vk::DrawIndirectCommand>() as u64;
        let per = std::mem::size_of::<PerDraw>() as u64;
        slot.point_indirect = gpu.create_buffer(cap * ind, vk::BufferUsageFlags::INDIRECT_BUFFER, MemKind::Dynamic)?;
        slot.trail_indirect = gpu.create_buffer(cap * ind, vk::BufferUsageFlags::INDIRECT_BUFFER, MemKind::Dynamic)?;
        slot.quad_indirect = gpu.create_buffer(cap * ind, vk::BufferUsageFlags::INDIRECT_BUFFER, MemKind::Dynamic)?;
        slot.point_draws = gpu.create_buffer(cap * per, vk::BufferUsageFlags::STORAGE_BUFFER, MemKind::Dynamic)?;
        slot.trail_draws = gpu.create_buffer(cap * per, vk::BufferUsageFlags::STORAGE_BUFFER, MemKind::Dynamic)?;
        slot.quad_draws = gpu.create_buffer(cap * per, vk::BufferUsageFlags::STORAGE_BUFFER, MemKind::Dynamic)?;
        slot.bright_draws = gpu.create_buffer(cap * std::mem::size_of::<BrightDraw>() as u64, vk::BufferUsageFlags::STORAGE_BUFFER, MemKind::Dynamic)?;
        slot.draw_capacity = cap as u32;
        let pi = [vk::DescriptorBufferInfo { buffer: slot.point_draws.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let qi = [vk::DescriptorBufferInfo { buffer: slot.quad_draws.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let ti = [vk::DescriptorBufferInfo { buffer: slot.trail_draws.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let bi = [vk::DescriptorBufferInfo { buffer: slot.bright_draws.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        unsafe {
            gpu.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&pi),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&qi),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&ti),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&bi),
                ],
                &[],
            );
        }
        Ok(())
    }

    /// Lista compacta do passe brilhante: cabe o total dos prefixos do quadro (nunca transborda).
    fn grow_bright_list(gpu: &Gpu, slot: &mut FrameSlot, capacity: u32) -> Result<()> {
        let cap = capacity.max(1).next_power_of_two();
        gpu.destroy_buffer(&mut slot.bright_list);
        // Núcleos no começo, raios do fim para trás (star_bright_cull.comp): 2 × cap entradas.
        slot.bright_list = gpu.create_buffer(2 * cap as u64 * 8, vk::BufferUsageFlags::STORAGE_BUFFER, MemKind::Device)?;
        slot.bright_list_capacity = cap;
        let info = [vk::DescriptorBufferInfo { buffer: slot.bright_list.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        unsafe {
            gpu.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(slot.set)
                    .dst_binding(8)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
        }
        Ok(())
    }

    fn grow_near_buffer(gpu: &Gpu, slot: &mut FrameSlot, capacity: u32) -> Result<()> {
        let cap = capacity.next_power_of_two();
        gpu.destroy_buffer(&mut slot.near);
        slot.near = gpu.create_buffer(
            cap as u64 * std::mem::size_of::<NearStar>() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            MemKind::Dynamic,
        )?;
        slot.near_capacity = cap;
        Ok(())
    }

    // ----------------------------------------------------------------------------------------
    // Swapchain e alvo HDR
    // ----------------------------------------------------------------------------------------

    /// Informa o novo tamanho da janela (em pixels). A recriação acontece no próximo `render`;
    /// com tamanho 0 (minimizada) `render` não desenha.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.requested_extent = (width, height);
        if (width, height) != (self.targets.extent.width, self.targets.extent.height) {
            self.swapchain_dirty = true;
        }
    }

    /// Tamanho atual do alvo de renderização (0×0 enquanto não há swapchain).
    pub fn extent(&self) -> (u32, u32) {
        (self.targets.extent.width, self.targets.extent.height)
    }

    fn destroy_target_views(&mut self) {
        unsafe {
            for &v in &self.targets.views {
                self.gpu.device.destroy_image_view(v, None);
            }
        }
        self.targets.views.clear();
        self.targets.images.clear();
        self.gpu.destroy_image(&mut self.targets.hdr);
    }

    fn recreate_targets(&mut self) -> Result<()> {
        unsafe {
            self.gpu.device.device_wait_idle()?;
            self.swapchain_dirty = false;
            let caps = self.gpu.surface_loader.get_physical_device_surface_capabilities(self.gpu.pdev, self.gpu.surface)?;
            let mut extent = caps.current_extent;
            if extent.width == u32::MAX {
                extent = vk::Extent2D {
                    width: self.requested_extent.0.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: self.requested_extent.1.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                };
            }
            self.destroy_target_views();
            if extent.width == 0 || extent.height == 0 || self.requested_extent.0 == 0 || self.requested_extent.1 == 0 {
                // Minimizada: fica sem alvo até o próximo resize.
                self.targets.extent = vk::Extent2D::default();
                return Ok(());
            }

            let formats = self.gpu.surface_loader.get_physical_device_surface_formats(self.gpu.pdev, self.gpu.surface)?;
            let format = formats
                .iter()
                .find(|f| f.format == SWAP_FORMAT && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .ok_or_else(|| anyhow!("a surface não oferece B8G8R8A8_UNORM / sRGB não linear"))?;
            let modes = self.gpu.surface_loader.get_physical_device_surface_present_modes(self.gpu.pdev, self.gpu.surface)?;
            let present_mode = if self.cfg.vsync {
                vk::PresentModeKHR::FIFO
            } else if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
                vk::PresentModeKHR::IMMEDIATE
            } else {
                vk::PresentModeKHR::FIFO
            };
            let mut image_count = caps.min_image_count + 1;
            if caps.max_image_count > 0 {
                image_count = image_count.min(caps.max_image_count);
            }
            let can_screenshot = caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
            let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
            if can_screenshot {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            let composite_alpha = if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) {
                vk::CompositeAlphaFlagsKHR::OPAQUE
            } else {
                vk::CompositeAlphaFlagsKHR::INHERIT
            };
            let old = self.targets.swapchain;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.gpu.surface)
                .min_image_count(image_count)
                .image_format(format.format)
                .image_color_space(format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(usage)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(composite_alpha)
                .present_mode(present_mode)
                .clipped(true)
                .old_swapchain(old);
            let swapchain = self.gpu.swapchain_loader.create_swapchain(&info, None).context("vkCreateSwapchainKHR")?;
            if old != vk::SwapchainKHR::null() {
                self.gpu.swapchain_loader.destroy_swapchain(old, None);
            }
            self.targets.swapchain = swapchain;
            self.targets.images = self.gpu.swapchain_loader.get_swapchain_images(swapchain)?;
            for &img in &self.targets.images {
                let v = self.gpu.create_view(img, SWAP_FORMAT)?;
                self.targets.views.push(v);
            }
            while self.targets.present_sems.len() < self.targets.images.len() {
                let s = self.gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                self.targets.present_sems.push(s);
            }
            self.targets.extent = extent;
            self.targets.can_screenshot = can_screenshot;
            self.targets.hdr = self.gpu.create_image_2d(
                self.hdr_vk_format,
                extent,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;
            let img_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: self.targets.hdr.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            self.gpu.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.comp_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&img_info)],
                &[],
            );
            log::info!(
                "swapchain {}x{} {:?}, {} imagens; alvo HDR {:?}",
                extent.width,
                extent.height,
                present_mode,
                self.targets.images.len(),
                self.hdr_vk_format
            );
            Ok(())
        }
    }

    // ----------------------------------------------------------------------------------------
    // Estrelas: alocação e upload
    // ----------------------------------------------------------------------------------------

    /// Sub-aloca um range no buffer grande e agenda o upload. Pode ser chamado a qualquer momento
    /// entre quadros. O range pode ser usado em draws imediatamente: se o upload ainda estiver na
    /// fila (orçamento de staging do quadro estourado), os draws que o tocam são pulados até ele
    /// chegar à GPU.
    pub fn alloc_stars(&mut self, stars: &[GpuStar]) -> Result<StarRange> {
        let count = u32::try_from(stars.len()).map_err(|_| anyhow!("estrelas demais num range"))?;
        if count == 0 {
            return Ok(StarRange::default());
        }
        let first = self.ranges.alloc(count).ok_or_else(|| {
            anyhow!(
                "buffer de estrelas cheio: pedido {count}, livres {} (maior bloco {})",
                self.ranges.capacity() - self.ranges.used(),
                self.ranges.largest_free()
            )
        })?;
        let range = StarRange { first, count };
        if !(self.pending.is_empty() && self.stage(first, stars, true) == stars.len()) {
            self.pending.push_back(PendingUpload { range, data: stars.to_vec(), done: 0 });
            self.pending_map.insert(first, count);
            self.pending_stars += count as u64;
        }
        Ok(range)
    }

    /// Libera um range. O espaço só volta ao alocador quando a GPU não pode mais estar usando-o
    /// (quadros em voo concluídos). O app não deve mais incluir o range em draws.
    pub fn free_stars(&mut self, range: StarRange) {
        if range.count == 0 {
            return;
        }
        if self.pending_map.remove(&range.first).is_some() {
            // Upload ainda na fila: cancela (a entrada da fila é descartada quando chegar a vez).
            if let Some(p) = self.pending.iter_mut().find(|p| p.range.first == range.first && !p.data.is_empty()) {
                self.pending_stars -= (p.range.count - p.done) as u64;
                p.data = Vec::new();
            }
        }
        self.deferred_frees.push_back((self.frame, range));
    }

    /// `true` se os dados do range já foram (ou serão, no próximo `render`) copiados para a GPU.
    pub fn is_uploaded(&self, range: StarRange) -> bool {
        !self.overlaps_pending(range.first, range.count)
    }

    #[inline]
    fn overlaps_pending(&self, first: u32, count: u32) -> bool {
        if self.pending_map.is_empty() || count == 0 {
            return false;
        }
        match self.pending_map.range(..first.saturating_add(count)).next_back() {
            Some((&pf, &pc)) => pf + pc > first,
            None => false,
        }
    }

    /// Copia estrelas para o anel de staging e agenda a cópia para `dst_first`. Com `all_or_nothing`
    /// só copia se couber tudo. Devolve quantas estrelas foram copiadas.
    fn stage(&mut self, dst_first: u32, stars: &[GpuStar], all_or_nothing: bool) -> usize {
        let cap = self.staging.size;
        let budget = self.tuning.upload_budget_bytes.min(cap / 4).max(STAR_BYTES);
        let total = stars.len() as u64 * STAR_BYTES;
        let want = total.min(budget.saturating_sub(self.staged_this_frame));
        if want < STAR_BYTES || (all_or_nothing && want < total) {
            return 0;
        }
        // Se o trecho contíguo até o fim do anel é curto demais, dá a volta (desperdiça o resto).
        let mut head = self.staging_head;
        let mut pos = head % cap;
        let need_contiguous = if all_or_nothing { want } else { want.min(1 << 20) };
        if cap - pos < need_contiguous {
            head += cap - pos;
            pos = 0;
        }
        let ring_free = cap.saturating_sub(head - self.staging_tail).min(cap - pos);
        let n = (want.min(ring_free) / STAR_BYTES) as usize;
        if n == 0 || (all_or_nothing && n < stars.len()) {
            return 0;
        }
        let bytes = n as u64 * STAR_BYTES;
        unsafe {
            std::ptr::copy_nonoverlapping(stars.as_ptr() as *const u8, self.staging.ptr.add(pos as usize), bytes as usize);
        }
        self.copies.push(vk::BufferCopy { src_offset: pos, dst_offset: dst_first as u64 * STAR_BYTES, size: bytes });
        self.staging_head = head + bytes;
        self.staged_this_frame += bytes;
        n
    }

    /// Move o que couber da fila de uploads pendentes para o anel de staging.
    fn pump_pending(&mut self) {
        while let Some(front) = self.pending.front() {
            if front.data.is_empty() {
                self.pending.pop_front();
                continue;
            }
            let mut p = self.pending.pop_front().unwrap();
            let n = self.stage(p.range.first + p.done, &p.data[p.done as usize..], false);
            p.done += n as u32;
            self.pending_stars -= n as u64;
            if p.done == p.range.count {
                self.pending_map.remove(&p.range.first);
            } else {
                self.pending.push_front(p);
                break;
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // Parâmetros
    // ----------------------------------------------------------------------------------------

    /// LUT temperatura → cor (ver `sv_core::color::build_color_lut`). Vale a partir do próximo quadro.
    pub fn set_color_lut(&mut self, lut: &[[f32; 4]; 256]) {
        self.lut = *lut;
        self.lut_max_channel = lut.iter().map(|c| c[0].max(c[1]).max(c[2])).fold(1e-6, f32::max);
    }

    /// Tabela da luz não resolvida (`sv_galaxy::Galaxy::faint_rgb_table`): `width` colunas de M_V
    /// × `height` linhas (populações), texel `[linha · width + coluna]`, RGBA (rgb = luminosidade
    /// colorida por estrela das estrelas mais fracas que o M_V da coluna, a = a mesma em V). Vira
    /// uma textura RGBA32F com filtro linear e CLAMP_TO_EDGE; a geometria (M_V da coluna) é a de
    /// `galaxy_model.glsl` (GM_FAINT_*). Espera a GPU; o cubemap é refeito no próximo quadro. A
    /// LUT de cor usada para montar a tabela deve ser a mesma de [`Renderer::set_color_lut`].
    pub fn set_unresolved_table(&mut self, texels: &[[f32; 4]], width: u32, height: u32) -> Result<()> {
        self.sky.upload_table(&self.gpu, self.cmd_pool, texels, width, height)
    }

    /// Teste/depuração: A_V (mag) do campo de extinção em uso nos pontos `rel` (relativos à
    /// câmera `camera_pos`), amostrado exatamente como nos vertex shaders das estrelas. Espera a GPU.
    #[doc(hidden)]
    pub fn probe_extinction(&mut self, camera_pos: DVec3, rel: &[Vec3]) -> Result<Vec<f32>> {
        self.sky.probe(&self.gpu, self.cmd_pool, camera_pos, rel)
    }

    pub fn tuning(&self) -> Tuning {
        self.tuning
    }

    /// Troca os ajustes. Se os parâmetros da PSF do telescópio mudaram, ela é recalculada (CPU,
    /// ~0.2–0.5 s) e reenviada (espera a GPU).
    pub fn set_tuning(&mut self, t: Tuning) {
        self.tuning = t;
        if t.psf() != self.psf.params {
            if let Err(e) = self.rebuild_psf() {
                log::error!("PSF do telescópio: {e:#}");
            }
        }
    }

    fn rebuild_psf(&mut self) -> Result<()> {
        let psf = psf::Psf::build(self.tuning.psf());
        unsafe { self.gpu.device.device_wait_idle()? };
        let image = Self::upload_psf(&self.gpu, self.cmd_pool, &psf)?;
        self.gpu.destroy_image(&mut self.psf_image);
        self.psf_image = image;
        self.psf = psf;
        Self::write_psf_sets(&self.gpu, &self.slots, self.psf_image.view, self.psf_sampler);
        Ok(())
    }

    /// Normalização da PSF do telescópio por canal (textura + picos + asas + halo; deve dar 1),
    /// λ/D em px e raio da textura (px). Diagnóstico.
    pub fn psf_info(&self) -> ([f32; 3], f32, f32) {
        (self.psf.norm, self.psf.lambda_d_px, self.psf.r_tex)
    }

    fn upload_psf(gpu: &Gpu, pool: vk::CommandPool, p: &psf::Psf) -> Result<Image> {
        let n = p.tex_n;
        let img = gpu.create_image_2d(
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Extent2D { width: n, height: n },
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )?;
        let bytes = (n * n) as u64 * 16;
        let mut staging = gpu.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC, MemKind::Staging)?;
        unsafe { std::ptr::copy_nonoverlapping(p.tex.as_ptr() as *const u8, staging.ptr, bytes as usize) };
        let (image, src) = (img.image, staging.buffer);
        let r = gpu.one_shot(pool, |cmd| unsafe {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let d = &gpu.device;
            image_barrier(d, cmd, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, S::NONE, A::NONE, S::COPY, A::TRANSFER_WRITE);
            let region = [vk::BufferImageCopy::default().image_subresource(COLOR_LAYERS).image_extent(vk::Extent3D { width: n, height: n, depth: 1 })];
            d.cmd_copy_buffer_to_image(cmd, src, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region);
            image_barrier(
                d,
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                S::COPY,
                A::TRANSFER_WRITE,
                S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
                A::SHADER_SAMPLED_READ,
            );
        });
        gpu.destroy_buffer(&mut staging);
        r?;
        Ok(img)
    }

    fn write_psf_sets(gpu: &Gpu, slots: &[FrameSlot], view: vk::ImageView, sampler: vk::Sampler) {
        let info = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        for slot in slots {
            unsafe {
                gpu.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(9)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&info)],
                    &[],
                );
            }
        }
    }

    fn max_point_side(&self) -> f32 {
        self.tuning.point_max_px.min(self.gpu.limits.point_size_range[1] - 1.0).max(2.0)
    }

    fn trail_point_max(&self) -> f32 {
        self.tuning.trail_point_max_px.clamp(0.0, self.max_point_side() - 8.0)
    }

    /// Energia (lum_v · exposure_scale / (4π d²), i.e. sem o fator de cor) acima da qual uma
    /// estrela PODE virar quad grande (não cabe num ponto de `Tuning::point_max_px`). O app conta
    /// em `bright_count` as estrelas do prefixo cuja energia na distância mínima do nó passa disto.
    /// Conservador: usa o maior canal da LUT atual e, com motion blur, o rastro mais longo que
    /// ainda vai para os pontos-com-rastro. Depende de `frame.kernel`, `saturation_level`,
    /// `psf_sigma_px` e `motion_blur`.
    pub fn bright_energy_threshold(&self, frame: &FrameParams) -> f32 {
        use std::f32::consts::PI;
        let s = frame.saturation_level.max(1e-12);
        let t = &self.tuning;
        let side = self.max_point_side();
        // Com motion blur, um ponto-com-rastro gasta até trail_point_max px do lado com o rastro.
        let l = if frame.motion_blur { self.trail_point_max() } else { 0.0 };
        let emax = match frame.kernel {
            Kernel::Compact => {
                // Disco/cápsula: meio-lado = L/2 + R + 0.7072, área = πR² + 2RL + π/12 = E/S.
                let r = (0.5 * (side - l) - 0.7072).max(0.0);
                let e_disc = s * (PI * r * r + 2.0 * r * l + PI / 12.0);
                // Quadrado/faixa (só existe enquanto w < compact_disc_px): meio-lado =
                // L/2 + (w + 1)/2 + 0.125, área = w(L + w).
                let w = (side - l - 1.25).max(1.0);
                if w < t.compact_disc_px { e_disc.min(s * w * (w + l)) } else { e_disc }
            }
            Kernel::Gaussian => {
                // Saturada: meio-lado = L/2 + ρc + x_r + δ; E = S·[πρc² + 2ρc(L + πB) + 2LB + C].
                let delta = 0.25f32;
                let a = (std::f32::consts::TAU * (frame.psf_sigma_px * frame.psf_sigma_px + 1.0 / 12.0 - delta * delta)).max(1e-6);
                let c = (t.kernel_cut / s).min(std::f32::consts::E.recip());
                let r2 = -(a / PI) * c.ln();
                let xr = r2.sqrt();
                let b = (0.5 * a.sqrt() * erf_approx((-c.ln()).sqrt()) - c * xr) / (1.0 - c);
                let cc = (a * (1.0 - c) - PI * r2 * c) / (1.0 - c);
                let rc = (0.5 * (side - l) - xr - delta).max(0.0);
                s * (PI * rc * rc + 2.0 * rc * (l + PI * b) + 2.0 * l * b + cc)
            }
        };
        // Passe brilhante também para as estrelas com PSF do instrumento ou comprimidas.
        let focal = 0.5 * self.targets.extent.height as f32 / (0.5 * frame.fov_y).tan();
        let emax = emax.min(self.fx_ubo(frame, focal)[0][2]);
        0.98 * emax / self.lut_max_channel
    }

    /// Parâmetros do passe brilhante (UBO fx0..fx3, ver shaders/common.glsl e fx.glsl).
    /// `focal` = distância focal em px (escala angular do modo olho).
    fn fx_ubo(&self, frame: &FrameParams, focal: f32) -> [[f32; 4]; 4] {
        const OFF: f32 = 3e38;
        let t = &self.tuning;
        let s = frame.saturation_level.max(1e-12);
        let e0 = t.fx_start.max(0.0) * s;
        let knee = match frame.compression {
            Compression::Faithful => OFF,
            Compression::Compressed => frame.compression_knee.max(1e-6) * s,
        };
        let px_per_deg = focal * std::f32::consts::PI / 180.0;
        let vis = t.fx_visible.max(1e-12) * s;
        let cut = t.fx_cut.max(1e-12) * s;
        let max_px = t.fx_max_px.max(4.0);
        match frame.instrument {
            Instrument::Compact => [[0.0, e0, knee, knee], [0.0, 0.0, 0.0, cut], [1.0, 1.0, 0.0, max_px], [0.0, 1.0, vis, 0.0]],
            // PSF física (psf.glsl): toda estrela acima de E0 vai para o passe brilhante; as partes
            // são truncadas no limiar de visibilidade (a energia truncada vai para o centro).
            Instrument::Telescope => [[1.0, e0, e0.min(knee), knee], [0.0, 0.0, 8.0, vis], [1.0, 1.0, 0.0, max_px], [0.0, 1.0, vis, 0.0]],
            Instrument::Eye => {
                let n = (t.eye_needles.clamp(2, 512) / 2) * 2;
                let r0 = (t.eye_r0_deg * px_per_deg).max(1.0);
                let ring = (t.eye_ring_deg * px_per_deg).max(4.0);
                let ring_w = t.eye_ring_width.max(0.01);
                // Frações saneadas: o núcleo nunca fica negativo.
                let fr = t.eye_corona_fraction.clamp(0.0, 0.95);
                let fg = t.eye_ring_fraction.clamp(0.0, 0.95 - fr);
                // Limiar do passe brilhante: o menor E_max em que algum efeito passa do limiar de
                // visibilidade (inverte fx_fractions em fx.glsl: pico = φ·(E_max − E0)/D ≥ vis·S).
                let from_peak = |phi: f32, denom: f32| if phi > 0.0 && denom.is_finite() { e0 + vis * denom / phi } else { OFF };
                let (n_b, c) = ring_norm_blue(ring, ring_w, max_px);
                let thr = from_peak(fr, n as f32 * r0).min(from_peak(fg, n_b / (1.0 - c)));
                [[2.0, e0, thr.min(knee), knee], [fr, fg, n as f32, cut], [r0, ring, ring_w, max_px], [0.6, eye_weight_sum(n / 2), vis, 0.0]]
            }
        }
    }

    /// Nº de raios (partes além do núcleo) do passe brilhante neste quadro.
    fn fx_rays(frame: &FrameParams, t: &Tuning) -> u32 {
        match frame.instrument {
            Instrument::Compact => 0,
            Instrument::Telescope => 8,
            Instrument::Eye => (t.eye_needles.clamp(2, 512) / 2) * 2,
        }
    }

    /// PNG (RGB, 8 bits) do próximo quadro composto (com a UI, se houver).
    pub fn request_screenshot(&mut self, path: PathBuf) {
        self.screenshot_path = Some(path);
    }

    /// Pede a leitura do alvo HDR do próximo quadro; o resultado sai em [`Renderer::take_hdr_readback`]
    /// logo depois do `render` correspondente.
    pub fn request_hdr_readback(&mut self) {
        self.hdr_readback_requested = true;
    }

    pub fn take_hdr_readback(&mut self) -> Option<HdrImage> {
        self.hdr_readback.take()
    }

    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    /// (erros, avisos) emitidos pelas validation layers desde o início do processo.
    pub fn validation_counts(&self) -> (u32, u32) {
        (gpu::VALIDATION_ERRORS.load(Ordering::Relaxed), gpu::VALIDATION_WARNINGS.load(Ordering::Relaxed))
    }

    /// `true` se as validation layers foram pedidas e estão de fato ativas.
    pub fn validation_active(&self) -> bool {
        self.gpu.validation_active
    }

    pub fn device_name(&self) -> &str {
        &self.gpu.device_name
    }

    // ----------------------------------------------------------------------------------------
    // Quadro
    // ----------------------------------------------------------------------------------------

    /// Desenha um quadro. `near`: estrelas próximas com posição relativa à câmera no fechamento
    /// (o renderer ordena de longe para perto); `near_offset_open` = câmera(fechamento) −
    /// câmera(abertura), i.e. o que somar a `NearStar::pos` para obter a posição relativa na abertura.
    pub fn render(
        &mut self,
        frame: &FrameParams,
        draws: &[StarDraw],
        near: &[NearStar],
        near_offset_open: Vec3,
        ui: Option<UiFrame>,
    ) -> Result<()> {
        let t_start = std::time::Instant::now();
        if self.swapchain_dirty {
            self.recreate_targets()?;
        }
        if self.targets.extent.width == 0 {
            return Ok(());
        }
        // Resoluções dos mapas do céu (Tuning): recria se mudaram (espera a GPU).
        self.sky.ensure_res(&self.gpu, self.cmd_pool, &self.tuning.sky(), frame.unresolved.then_some(frame.camera_pos))?;
        let si = (self.frame % FRAMES as u64) as usize;
        unsafe {
            let fence = self.slots[si].fence;
            self.gpu.device.wait_for_fences(&[fence], true, u64::MAX)?;
        }
        self.collect_slot(si)?;

        // Imagem do swapchain.
        let image_index = unsafe {
            match self.gpu.swapchain_loader.acquire_next_image(
                self.targets.swapchain,
                u64::MAX,
                self.slots[si].acquire_sem,
                vk::Fence::null(),
            ) {
                Ok((i, suboptimal)) => {
                    if suboptimal {
                        self.swapchain_dirty = true;
                    }
                    i as usize
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.swapchain_dirty = true;
                    return Ok(());
                }
                Err(e) => bail!("vkAcquireNextImageKHR: {e}"),
            }
        };

        // Uploads: fila pendente primeiro, depois grava as cópias deste quadro.
        self.pump_pending();

        let extent = self.targets.extent;
        let (w, h) = (extent.width as f32, extent.height as f32);
        let focal = 0.5 * h / (0.5 * frame.fov_y).tan();
        let mb = frame.motion_blur;
        let view_open = if mb { frame.view_open } else { frame.view_now };
        let view_mid = if mb { (frame.view_now + view_open) * 0.5 } else { frame.view_now };
        let max_side = self.max_point_side();

        // Corte coerente com m_lim? (a luz não resolvida usa m_lim; as estrelas, e_cut_v)
        if !self.warned_cut && frame.unresolved {
            let want = cut_energy_v(frame.exposure_scale, frame.m_lim);
            if (frame.e_cut_v / want - 1.0).abs() > 1e-2 {
                log::warn!(
                    "FrameParams: e_cut_v = {:e} não corresponde a m_lim = {} (esperado {:e}); a energia não se conserva no corte",
                    frame.e_cut_v,
                    frame.m_lim,
                    want
                );
                self.warned_cut = true;
            }
        }

        // UBO (a parte do céu é preenchida depois das montagens do quadro, que podem trocar o campo).
        let mut ubo = {
            let t = &self.tuning;
            let k = frame.exposure_scale / (4.0 * std::f32::consts::PI);
            FrameUbo {
                view_now: mat3_cols(&frame.view_now),
                view_open: mat3_cols(&view_open),
                view_mid: mat3_cols(&view_mid),
                proj: [focal, 0.5 * w, 0.5 * h, self.gpu.limits.point_size_granularity],
                inv_half: [2.0 / w, 2.0 / h, max_side, t.trail_min_radius_px],
                photo: [
                    k.log2() - sv_core::LUM_CODE_BIAS,
                    frame.e_cut_v,
                    std::f32::consts::TAU * (frame.psf_sigma_px * frame.psf_sigma_px + 1.0 / 12.0),
                    frame.saturation_level,
                ],
                kern: [t.kernel_cut, t.bilinear_lo, 1.0 / (t.bilinear_hi - t.bilinear_lo).max(1e-12), k],
                comp: {
                    let lo = t.compact_square_px.max(1.0);
                    [lo, t.compact_disc_px.max(lo + 1e-3), 1.0 / frame.saturation_level.max(1e-12), 0.0]
                },
                near: {
                    let o = if mb { near_offset_open } else { Vec3::ZERO };
                    [o.x, o.y, o.z, t.limb_darkening]
                },
                sky: [[0.0; 4]; 3],
                fx: self.fx_ubo(frame, focal),
                psf: self.psf.ubo(),
                psf_tab: self.psf.tab,
                lut: self.lut,
            }
        };

        // Draws: roteamento por draw e escrita dos buffers indirect / por draw.
        if draws.len() as u32 > self.slots[si].draw_capacity {
            Self::grow_draw_buffers(&self.gpu, &mut self.slots[si], draws.len() as u32)?;
        }
        let mut n_point = 0u32;
        let mut n_trail = 0u32;
        let mut n_quad = 0u32;
        let mut point_stars = 0u64;
        let mut trail_stars = 0u64;
        let mut quad_stars = 0u64;
        let mut n_bright = 0u32;
        let mut bright_stars = 0u64;
        let n_rays = Self::fx_rays(frame, &self.tuning);
        let near_verts = 6 * (1 + n_rays);
        let trail_point_max = self.trail_point_max();
        let mut skipped = 0u32;
        {
            let slot = &self.slots[si];
            let pi = slot.point_indirect.ptr as *mut vk::DrawIndirectCommand;
            let qi = slot.quad_indirect.ptr as *mut vk::DrawIndirectCommand;
            let ti = slot.trail_indirect.ptr as *mut vk::DrawIndirectCommand;
            let pd = slot.point_draws.ptr as *mut PerDraw;
            let td = slot.trail_draws.ptr as *mut PerDraw;
            let qd = slot.quad_draws.ptr as *mut PerDraw;
            let bd = slot.bright_draws.ptr as *mut BrightDraw;
            // Limite superior do rastro (px) de qualquer estrela de um draw:
            // (ângulo de rotação + |Δoffset| / min_dist) × px/rad no canto da tela.
            let rot = if mb {
                let dm = frame.view_now - view_open;
                ((dm.x_axis.length_squared() + dm.y_axis.length_squared() + dm.z_axis.length_squared()) * 0.5).sqrt()
            } else {
                0.0
            };
            let px_per_rad = focal * (1.0 + (0.25 * (w * w + h * h)) / (focal * focal)) * 1.05;
            let rot_px = rot * px_per_rad;
            let force = self.tuning.force_quads;
            let check_pending = !self.pending_map.is_empty();
            for d in draws {
                if d.count == 0 {
                    continue;
                }
                if check_pending && self.overlaps_pending(d.first, d.count) {
                    skipped += 1;
                    continue;
                }
                let nr2 = d.near_radius * d.near_radius;
                let (trail, delta) = if mb {
                    let delta = d.offset_now - d.offset_open;
                    let dl = delta.length();
                    let tr = if dl == 0.0 { rot_px } else { rot_px + dl / d.min_dist.max(0.0) * px_per_rad };
                    (tr, delta)
                } else {
                    (0.0, Vec3::ZERO)
                };
                let bright = d.bright_count.min(d.count);
                let bright_end = f32::from_bits(d.first + bright);
                // Passe brilhante: o prefixo inteiro (o VS descarta quem não precisa).
                let mut push_bright = |a: [f32; 4], b: [f32; 4]| {
                    if bright > 0 {
                        unsafe {
                            bd.add(n_bright as usize).write(BrightDraw { a, b, c: [d.first, bright, bright_stars as u32, 0] });
                        }
                        n_bright += 1;
                        bright_stars += bright as u64;
                    }
                };
                if !force && trail < 0.5 {
                    // Sem rastro: pontos no meio do obturador (+ prefixo brilhante, modo 0).
                    let half = delta * 0.5;
                    let mid = d.offset_now - half;
                    unsafe {
                        pi.add(n_point as usize).write(vk::DrawIndirectCommand {
                            vertex_count: d.count,
                            instance_count: 1,
                            first_vertex: d.first,
                            first_instance: 0,
                        });
                        pd.add(n_point as usize).write(PerDraw { a: [mid.x, mid.y, mid.z, nr2], b: [half.x, half.y, half.z, bright_end] });
                    }
                    n_point += 1;
                    point_stars += d.count as u64;
                    push_bright([mid.x, mid.y, mid.z, nr2], [half.x, half.y, half.z, 0.0]);
                } else {
                    // Com rastro. Comparações negadas para NaN/inf caírem nos quads.
                    let open = if mb { d.offset_open } else { d.offset_now };
                    let a = [d.offset_now.x, d.offset_now.y, d.offset_now.z, nr2];
                    let as_points = !force && trail <= trail_point_max;
                    if as_points {
                        // Rastro curto: pontos-com-rastro.
                        unsafe {
                            ti.add(n_trail as usize).write(vk::DrawIndirectCommand {
                                vertex_count: d.count,
                                instance_count: 1,
                                first_vertex: d.first,
                                first_instance: 0,
                            });
                            td.add(n_trail as usize).write(PerDraw { a, b: [open.x, open.y, open.z, bright_end] });
                        }
                        n_trail += 1;
                        trail_stars += d.count as u64;
                    } else {
                        // Rastro longo: quads orientados (o draw inteiro, menos o que vai ao passe brilhante).
                        unsafe {
                            qi.add(n_quad as usize).write(vk::DrawIndirectCommand {
                                vertex_count: 4,
                                instance_count: d.count,
                                first_vertex: 0,
                                first_instance: d.first,
                            });
                            qd.add(n_quad as usize).write(PerDraw { a, b: [open.x, open.y, open.z, bright_end] });
                        }
                        n_quad += 1;
                        quad_stars += d.count as u64;
                    }
                    push_bright(a, [open.x, open.y, open.z, 1.0]);
                }
            }
        }

        // Passe brilhante: comando indireto (instanceCount = 0, a seleção conta) e lista do tamanho do total.
        {
            let total = bright_stars.min(u32::MAX as u64 / 2) as u32;
            if total > self.slots[si].bright_list_capacity {
                Self::grow_bright_list(&self.gpu, &mut self.slots[si], total)?;
            }
            let slot = &self.slots[si];
            let bc = BrightCmd { core: [6, 0, 0, 0], arms: [6 * n_rays, 0, 0, 0], total, n_draws: n_bright, capacity: slot.bright_list_capacity, pad: 0 };
            unsafe { (slot.bright_cmd.ptr as *mut BrightCmd).write(bc) };
        }

        // Lista near: de longe para perto.
        if near.len() as u32 > self.slots[si].near_capacity {
            Self::grow_near_buffer(&self.gpu, &mut self.slots[si], near.len() as u32)?;
        }
        self.near_order.clear();
        self.near_order.extend(near.iter().enumerate().map(|(i, s)| (Vec3::from_array(s.pos).length_squared(), i as u32)));
        self.near_order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        {
            let dst = self.slots[si].near.ptr as *mut NearStar;
            for (k, &(_, i)) in self.near_order.iter().enumerate() {
                unsafe { dst.add(k).write(near[i as usize]) };
            }
        }

        // Texturas do egui (upload síncrono do próprio egui-ash-renderer; só quando mudam).
        let mut ui = ui;
        if let (Some(ui), Some(egui)) = (ui.as_mut(), self.egui.as_mut()) {
            for (id, deltas) in ui.textures_delta.set.drain() {
                for delta in deltas {
                    egui.set_texture(self.gpu.queue, self.egui_pool, id, &delta).map_err(|e| anyhow!("egui set_texture: {e}"))?;
                }
            }
            self.slots[si].egui_free.extend(ui.textures_delta.free.drain());
        }

        let want_hdr = std::mem::take(&mut self.hdr_readback_requested);
        let shot = self.screenshot_path.take().filter(|_| {
            if !self.targets.can_screenshot {
                log::error!("screenshot: o swapchain não suporta TRANSFER_SRC");
            }
            self.targets.can_screenshot
        });
        let hdr_bpp: u64 = if self.cfg.hdr_format == HdrFormat::Rgba32F { 16 } else { 8 };
        let npix = extent.width as u64 * extent.height as u64;
        if want_hdr && self.hdr_readback_buf.size < npix * hdr_bpp {
            unsafe { self.gpu.device.device_wait_idle()? };
            self.gpu.destroy_buffer(&mut self.hdr_readback_buf);
            self.hdr_readback_buf = self.gpu.create_buffer(npix * hdr_bpp, vk::BufferUsageFlags::TRANSFER_DST, MemKind::Readback)?;
        }
        if shot.is_some() && self.screenshot_buf.size < npix * 4 {
            unsafe { self.gpu.device.device_wait_idle()? };
            self.gpu.destroy_buffer(&mut self.screenshot_buf);
            self.screenshot_buf = self.gpu.create_buffer(npix * 4, vk::BufferUsageFlags::TRANSFER_DST, MemKind::Readback)?;
        }

        // ---------------- Gravação do command buffer ----------------
        let d = &self.gpu.device;
        let slot = &self.slots[si];
        let cmd = slot.cmd;
        let swap_image = self.targets.images[image_index];
        let hdr_image = self.targets.hdr.image;
        use vk::AccessFlags2 as A;
        use vk::ImageLayout as L;
        use vk::PipelineStageFlags2 as S;
        let sky_report;
        unsafe {
            d.reset_fences(&[slot.fence])?;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_reset_query_pool(cmd, slot.query_pool, 0, QUERY_COUNT);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 0);

            if !self.copies.is_empty() {
                d.cmd_copy_buffer(cmd, self.staging.buffer, self.star_buffer.buffer, &self.copies);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COPY)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::VERTEX_ATTRIBUTE_INPUT)
                    .dst_access_mask(A::VERTEX_ATTRIBUTE_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
            // Contador de estrelas comprimidas: zera antes dos fragment shaders.
            d.cmd_fill_buffer(cmd, slot.fx_counter.buffer, 0, vk::WHOLE_SIZE, 0);
            {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::CLEAR)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::FRAGMENT_SHADER)
                    .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 1);

            // Mapas do céu (compute): campo de extinção e luz não resolvida, timestamps 7 e 8.
            let sky_in = sky::SkyInputs {
                cam: frame.camera_pos,
                m_lim: frame.m_lim,
                dust: frame.dust,
                unresolved: frame.unresolved,
                step_scale: frame.unresolved_step_scale,
            };
            sky_report = self.sky.record(&self.gpu, cmd, self.frame, &sky_in, &self.tuning.sky(), slot.query_pool, 7, 8);
            ubo.sky = self.sky.ubo(frame.camera_pos, frame.dust);
            std::ptr::copy_nonoverlapping(&ubo as *const FrameUbo as *const u8, slot.ubo.ptr, std::mem::size_of::<FrameUbo>());

            // Seleção do passe brilhante (compute, timestamps 11 e 12): lista compacta das estrelas
            // dos prefixos que precisam dele, com o campo de extinção deste quadro.
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 11);
            let ki = match frame.kernel {
                Kernel::Compact => 0,
                Kernel::Gaussian => 1,
            };
            if n_bright > 0 {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .src_access_mask(A::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(S::COMPUTE_SHADER)
                    .dst_access_mask(A::SHADER_SAMPLED_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.bright_cull_pipeline[ki]);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.star_layout, 0, &[slot.set, self.sky.field_set()], &[]);
                let groups = (bright_stars as u32).div_ceil(64);
                let gx = groups.min(65535);
                d.cmd_dispatch(cmd, gx, groups.div_ceil(gx), 1);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .src_access_mask(A::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(S::DRAW_INDIRECT | S::VERTEX_SHADER)
                    .dst_access_mask(A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 12);

            // Alvo HDR.
            image_barrier(
                d,
                cmd,
                hdr_image,
                L::UNDEFINED,
                L::COLOR_ATTACHMENT_OPTIMAL,
                S::FRAGMENT_SHADER | S::COPY | S::COLOR_ATTACHMENT_OUTPUT,
                A::NONE,
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_WRITE | A::COLOR_ATTACHMENT_READ,
            );
            let full = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
            // Com luz não resolvida, o passe de tela cheia escreve todos os pixels (sem blending) e
            // faz o papel do clear.
            let draw_unres = self.sky.can_draw_unresolved(&sky_in);
            let hdr_att = [vk::RenderingAttachmentInfo::default()
                .image_view(self.targets.hdr.view)
                .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(if draw_unres { vk::AttachmentLoadOp::DONT_CARE } else { vk::AttachmentLoadOp::CLEAR })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&hdr_att),
            );
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: w, height: h, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cmd, 0, &[full]);
            // Luz não resolvida primeiro (substitui o clear; estrelas e near somam por cima).
            if draw_unres {
                self.sky.draw_unresolved(&self.gpu, cmd, &view_mid, focal, w, h, frame.exposure_scale);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 9);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.star_layout, 0, &[slot.set, self.sky.field_set()], &[]);
            d.cmd_bind_vertex_buffers(cmd, 0, &[self.star_buffer.buffer], &[0]);
            let stride = std::mem::size_of::<vk::DrawIndirectCommand>() as u32;
            if n_point > 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.point_pipeline[ki]);
                d.cmd_draw_indirect(cmd, slot.point_indirect.buffer, 0, n_point, stride);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 2);
            if n_trail > 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.trail_pipeline[ki]);
                d.cmd_draw_indirect(cmd, slot.trail_indirect.buffer, 0, n_trail, stride);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 6);
            if n_quad > 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.quad_pipeline[ki]);
                d.cmd_draw_indirect(cmd, slot.quad_indirect.buffer, 0, n_quad, stride);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 3);
            if n_bright > 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.bright_pipeline[ki]);
                d.cmd_draw_indirect(cmd, slot.bright_cmd.buffer, 0, 2, stride);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 10);
            if !near.is_empty() {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.near_pipeline[ki]);
                d.cmd_bind_vertex_buffers(cmd, 0, &[slot.near.buffer], &[0]);
                d.cmd_draw(cmd, near_verts, near.len() as u32, 0, 0);
            }
            d.cmd_end_rendering(cmd);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 4);
            {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::FRAGMENT_SHADER)
                    .src_access_mask(A::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(S::HOST)
                    .dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }

            if want_hdr {
                image_barrier(
                    d,
                    cmd,
                    hdr_image,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                    L::TRANSFER_SRC_OPTIMAL,
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_WRITE,
                    S::COPY,
                    A::TRANSFER_READ,
                );
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })];
                d.cmd_copy_image_to_buffer(cmd, hdr_image, L::TRANSFER_SRC_OPTIMAL, self.hdr_readback_buf.buffer, &region);
                image_barrier(
                    d,
                    cmd,
                    hdr_image,
                    L::TRANSFER_SRC_OPTIMAL,
                    L::SHADER_READ_ONLY_OPTIMAL,
                    S::COPY,
                    A::TRANSFER_READ,
                    S::FRAGMENT_SHADER,
                    A::SHADER_SAMPLED_READ,
                );
            } else {
                image_barrier(
                    d,
                    cmd,
                    hdr_image,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                    L::SHADER_READ_ONLY_OPTIMAL,
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_WRITE,
                    S::FRAGMENT_SHADER,
                    A::SHADER_SAMPLED_READ,
                );
            }

            // Composição + UI no swapchain.
            image_barrier(
                d,
                cmd,
                swap_image,
                L::UNDEFINED,
                L::COLOR_ATTACHMENT_OPTIMAL,
                S::COLOR_ATTACHMENT_OUTPUT,
                A::NONE,
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_WRITE | A::COLOR_ATTACHMENT_READ,
            );
            let swap_att = [vk::RenderingAttachmentInfo::default()
                .image_view(self.targets.views[image_index])
                .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&swap_att),
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.comp_pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.comp_layout, 0, &[self.comp_set], &[]);
            let push: [u32; 3] =
                [(frame.tonemap == Tonemap::HuePreserve) as u32, frame.dither as u32, self.frame as u32];
            d.cmd_push_constants(cmd, self.comp_layout, vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::bytes_of(&push));
            d.cmd_draw(cmd, 3, 1, 0, 0);
            if let (Some(ui), Some(egui)) = (ui.as_ref(), self.egui.as_mut()) {
                egui.cmd_draw(cmd, extent, ui.pixels_per_point, &ui.primitives).map_err(|e| anyhow!("egui cmd_draw: {e}"))?;
            }
            d.cmd_end_rendering(cmd);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, slot.query_pool, 5);

            if shot.is_some() {
                image_barrier(
                    d,
                    cmd,
                    swap_image,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                    L::TRANSFER_SRC_OPTIMAL,
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_WRITE,
                    S::COPY,
                    A::TRANSFER_READ,
                );
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(COLOR_LAYERS)
                    .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })];
                d.cmd_copy_image_to_buffer(cmd, swap_image, L::TRANSFER_SRC_OPTIMAL, self.screenshot_buf.buffer, &region);
                image_barrier(d, cmd, swap_image, L::TRANSFER_SRC_OPTIMAL, L::PRESENT_SRC_KHR, S::COPY, A::TRANSFER_READ, S::NONE, A::NONE);
            } else {
                image_barrier(
                    d,
                    cmd,
                    swap_image,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                    L::PRESENT_SRC_KHR,
                    S::COLOR_ATTACHMENT_OUTPUT,
                    A::COLOR_ATTACHMENT_WRITE,
                    S::NONE,
                    A::NONE,
                );
            }
            d.end_command_buffer(cmd)?;

            let wait = [vk::SemaphoreSubmitInfo::default().semaphore(slot.acquire_sem).stage_mask(S::COLOR_ATTACHMENT_OUTPUT)];
            let signal = [vk::SemaphoreSubmitInfo::default().semaphore(self.targets.present_sems[image_index]).stage_mask(S::ALL_COMMANDS)];
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait)
                .command_buffer_infos(&cmds)
                .signal_semaphore_infos(&signal)];
            d.queue_submit2(self.gpu.queue, &submit, slot.fence).context("vkQueueSubmit2")?;
        }

        // Estado pós-submit.
        let uploaded_bytes = self.staged_this_frame;
        self.copies.clear();
        self.staged_this_frame = 0;
        self.slots[si].staging_head = self.staging_head;
        self.slots[si].queries_valid = true;
        self.slots[si].sky_rows = (sky_report.field_rows, sky_report.cube_rows);

        // Leituras (raras): espera o quadro terminar e lê os buffers mapeados.
        if want_hdr || shot.is_some() {
            unsafe {
                self.gpu.device.wait_for_fences(&[self.slots[si].fence], true, u64::MAX)?;
            }
            if want_hdr {
                let n = npix as usize * 4;
                let mut data = vec![0f32; n];
                unsafe {
                    if hdr_bpp == 16 {
                        std::ptr::copy_nonoverlapping(self.hdr_readback_buf.ptr, data.as_mut_ptr() as *mut u8, n * 4);
                    } else {
                        let src = std::slice::from_raw_parts(self.hdr_readback_buf.ptr as *const u16, n);
                        for (o, &hf) in data.iter_mut().zip(src) {
                            *o = gpu::half_to_f32(hf);
                        }
                    }
                }
                self.hdr_readback = Some(HdrImage { width: extent.width, height: extent.height, data });
            }
            if let Some(path) = shot {
                let n = npix as usize;
                let src = unsafe { std::slice::from_raw_parts(self.screenshot_buf.ptr, n * 4) };
                let mut rgb = vec![0u8; n * 3];
                for (o, p) in rgb.chunks_exact_mut(3).zip(src.chunks_exact(4)) {
                    o[0] = p[2];
                    o[1] = p[1];
                    o[2] = p[0];
                }
                write_png(&path, extent.width, extent.height, &rgb).with_context(|| format!("gravando {}", path.display()))?;
                log::info!("screenshot gravada em {}", path.display());
            }
        }

        unsafe {
            let wait = [self.targets.present_sems[image_index]];
            let swapchains = [self.targets.swapchain];
            let indices = [image_index as u32];
            let info = vk::PresentInfoKHR::default().wait_semaphores(&wait).swapchains(&swapchains).image_indices(&indices);
            match self.gpu.swapchain_loader.queue_present(self.gpu.queue, &info) {
                Ok(suboptimal) => {
                    if suboptimal {
                        self.swapchain_dirty = true;
                    }
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.swapchain_dirty = true,
                Err(e) => bail!("vkQueuePresentKHR: {e}"),
            }
        }

        let frame_buffers: u64 = self
            .slots
            .iter()
            .map(|s| {
                s.ubo.size
                    + s.point_indirect.size
                    + s.trail_indirect.size
                    + s.quad_indirect.size
                    + s.point_draws.size
                    + s.trail_draws.size
                    + s.quad_draws.size
                    + s.bright_cmd.size
                    + s.bright_list.size
                    + s.bright_draws.size
                    + s.fx_counter.size
                    + s.near.size
            })
            .sum();
        let st = &mut self.stats;
        st.frame = self.frame;
        st.point_draws = n_point;
        st.trail_point_draws = n_trail;
        st.quad_draws = n_quad;
        st.skipped_draws = skipped;
        st.point_stars = point_stars;
        st.trail_point_stars = trail_stars;
        st.quad_stars = quad_stars;
        st.bright_draws = n_bright;
        st.bright_stars = bright_stars;
        st.near_stars = near.len() as u32;
        st.stars_allocated = self.ranges.used();
        st.star_capacity = self.ranges.capacity();
        st.largest_free_range = self.ranges.largest_free();
        st.pending_upload_stars = self.pending_stars;
        st.uploaded_bytes = uploaded_bytes;
        st.star_buffer_bytes = self.star_buffer.size;
        st.staging_bytes = self.staging.size;
        st.hdr_target_bytes = self.targets.hdr.bytes;
        st.frame_buffers_bytes = frame_buffers;
        st.ext_field_urgent = sky_report.field_urgent;
        st.unresolved_urgent = sky_report.cube_urgent;
        st.ext_field_age_frames = sky_report.field_age_frames;
        st.unresolved_age_frames = sky_report.cube_age_frames;
        st.unresolved_age_ms = sky_report.cube_age_ms;
        st.unresolved_accum = sky_report.cube_accum;
        st.sky_bytes = sky_report.bytes;
        st.unresolved_res_now = sky_report.cube_res;
        st.gpu_memory_bytes = self.star_buffer.size
            + self.staging.size
            + self.targets.hdr.bytes
            + frame_buffers
            + self.hdr_readback_buf.size
            + self.screenshot_buf.size
            + sky_report.bytes;
        st.cpu_render_ms = t_start.elapsed().as_secs_f32() * 1e3;
        self.frame += 1;
        Ok(())
    }

    /// Chamado depois de esperar a fence do slot: o quadro N−2 terminou. Lê os timestamps, devolve
    /// o espaço do anel de staging e dos ranges liberados, e libera texturas do egui.
    fn collect_slot(&mut self, si: usize) -> Result<()> {
        let slot = &mut self.slots[si];
        if slot.queries_valid {
            let mut ts = [0u64; QUERY_COUNT as usize];
            let ok = unsafe {
                self.gpu.device.get_query_pool_results(slot.query_pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64).is_ok()
            };
            if ok {
                let p = self.gpu.limits.timestamp_period as f64 * 1e-6;
                let ms = |a: usize, b: usize| (ts[b].wrapping_sub(ts[a]) as f64 * p) as f32;
                self.stats.gpu_upload_ms = ms(0, 1);
                self.stats.gpu_ext_field_ms = ms(1, 7);
                self.stats.gpu_unresolved_build_ms = ms(7, 8);
                self.stats.gpu_unresolved_draw_ms = ms(12, 9);
                // Linhas do mesmo quadro dos tempos; corrige o custo estimado por linha.
                self.stats.ext_field_rows = slot.sky_rows.0;
                self.stats.unresolved_rows = slot.sky_rows.1;
                self.sky.feedback(slot.sky_rows, ms(1, 8));
                self.stats.gpu_points_ms = ms(9, 2);
                self.stats.gpu_trail_points_ms = ms(2, 6);
                self.stats.gpu_quads_ms = ms(6, 3);
                self.stats.gpu_bright_cull_ms = ms(11, 12);
                self.stats.gpu_bright_ms = ms(3, 10) + ms(11, 12);
                self.stats.gpu_near_ms = ms(10, 4);
                self.stats.gpu_composite_ms = ms(4, 5);
                self.stats.gpu_total_ms = ms(0, 5);
            }
        }
        if slot.queries_valid {
            self.stats.compressed_stars = unsafe { (slot.fx_counter.ptr as *const u32).read_volatile() };
            self.stats.bright_drawn = unsafe { (slot.bright_cmd.ptr as *const BrightCmd).read_volatile().core[1] };
        }
        self.staging_tail = self.staging_tail.max(slot.staging_head);
        if let Some(egui) = self.egui.as_mut() {
            for id in slot.egui_free.drain(..) {
                egui.free_texture(id).map_err(|e| anyhow!("egui free_texture: {e}"))?;
            }
        }
        // Ranges liberados antes do quadro `frame − 1` não são mais usados por nenhum quadro em voo.
        while let Some(&(stamp, range)) = self.deferred_frees.front() {
            if stamp + 1 > self.frame {
                break;
            }
            self.deferred_frees.pop_front();
            self.ranges.free(range.first, range.count);
        }
        Ok(())
    }
}

fn write_png(path: &std::path::Path, width: u32, height: u32, rgb: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    w.write_image_data(rgb)?;
    w.finish()?;
    Ok(())
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.egui = None;
            self.destroy_target_views();
            let d = &self.gpu.device;
            for &s in &self.targets.present_sems {
                d.destroy_semaphore(s, None);
            }
            if self.targets.swapchain != vk::SwapchainKHR::null() {
                self.gpu.swapchain_loader.destroy_swapchain(self.targets.swapchain, None);
            }
            for slot in &mut self.slots {
                d.destroy_fence(slot.fence, None);
                d.destroy_semaphore(slot.acquire_sem, None);
                d.destroy_query_pool(slot.query_pool, None);
                for b in [
                    &mut slot.ubo,
                    &mut slot.point_indirect,
                    &mut slot.trail_indirect,
                    &mut slot.quad_indirect,
                    &mut slot.point_draws,
                    &mut slot.trail_draws,
                    &mut slot.quad_draws,
                    &mut slot.bright_cmd,
                    &mut slot.bright_draws,
                    &mut slot.bright_list,
                    &mut slot.fx_counter,
                    &mut slot.near,
                ] {
                    self.gpu.destroy_buffer(b);
                }
            }
            for b in [&mut self.star_buffer, &mut self.staging, &mut self.screenshot_buf, &mut self.hdr_readback_buf] {
                self.gpu.destroy_buffer(b);
            }
            d.destroy_sampler(self.sampler, None);
            d.destroy_sampler(self.psf_sampler, None);
            self.gpu.destroy_image(&mut self.psf_image);
            self.sky.destroy(&self.gpu);
            for k in 0..2 {
                d.destroy_pipeline(self.point_pipeline[k], None);
                d.destroy_pipeline(self.trail_pipeline[k], None);
                d.destroy_pipeline(self.quad_pipeline[k], None);
                d.destroy_pipeline(self.bright_pipeline[k], None);
                d.destroy_pipeline(self.bright_cull_pipeline[k], None);
                d.destroy_pipeline(self.near_pipeline[k], None);
            }
            d.destroy_pipeline(self.comp_pipeline, None);
            d.destroy_pipeline_layout(self.star_layout, None);
            d.destroy_pipeline_layout(self.comp_layout, None);
            d.destroy_descriptor_set_layout(self.star_set_layout, None);
            d.destroy_descriptor_set_layout(self.comp_set_layout, None);
            d.destroy_descriptor_pool(self.desc_pool, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_command_pool(self.egui_pool, None);
            self.gpu.destroy();
        }
    }
}
