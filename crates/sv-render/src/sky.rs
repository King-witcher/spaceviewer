//! Mapas do céu centrados na câmera, montados por compute shaders e atualizados aos poucos:
//!
//! * **Campo de extinção** (`shaders/ext_field.comp`): textura 3D R16F (R32F se a GPU não grava R16F), (N + 2)² direções de um
//!   mapa octaédrico (eixo = polo galáctico, 1 texel de borda com as direções do outro lado da
//!   costura) × K fatias de profundidade; texel = A_V (mag) acumulada da câmera do campo até a
//!   fatia. A coordenada de profundidade (`shaders/sky.glsl`) é
//!   `w(s) = ln(1 + s/s0) + β·|asinh(ẑ_f/H) − asinh(ẑ(s)/H)|` (z de mundo do ponto limitado a
//!   ±2 kpc; s0 = 50 pc, H = 50 pc, β = 1): fatias
//!   log-espaçadas a partir da câmera, adensadas onde o raio atravessa o plano galáctico. Os
//!   vertex shaders das estrelas fazem UMA amostra trilinear no ponto da estrela relativo à câmera
//!   do campo (a correção câmera atual − câmera do campo vai no UBO), então um campo um pouco
//!   velho só erra a poeira do trecho perto da câmera.
//! * **Luz não resolvida** (`shaders/unresolved.comp`): cubemap RGBA16F F×F×6 de radiância
//!   (L☉V·pc⁻²·sr⁻¹, sRGB linear), um `gm_unresolved_radiance` por texel; um passe de tela cheia
//!   (`shaders/unresolved_draw.frag`) soma radiância × exposure_scale × ângulo sólido do pixel no
//!   alvo HDR, antes das estrelas.
//! * **Mapa de detalhe** (mesmo shader, variante `.patch`): o cubemap tem texel de ~2/F rad, dezenas
//!   de pixels com campo estreito. Quando ele fica mais grosso que `Tuning::unresolved_patch_px`
//!   pixels, um mapa 2D RGBA16F alinhado à vista (projeção gnômica, texel = `patch_px` px no
//!   centro, PATCH_MARGIN além da tela em cada eixo) é montado do mesmo jeito; o passe de tela cheia
//!   o usa onde ele cobre o pixel e cai para o cubemap fora dele (transição nos últimos PATCH_BLEND
//!   texels). Ele é remontado quando a tela sai dele (girou mais que a margem), quando o zoom passa
//!   de PATCH_ZOOM × o da montagem, ou pelas mesmas regras de câmera/m_lim do cubemap; enquanto a
//!   nova montagem anda, o anterior (ou o cubemap) é desenhado. O mapa guarda radiância, então o
//!   brilho por pixel não depende do FOV nem da resolução do mapa (só exposure × Ω do pixel).
//!
//! Atualização: cada mapa tem duas imagens (frente = a que é lida, fundo = a que está sendo
//! montada). Uma montagem é dividida em faixas de linhas, `Tuning::sky_update_frames` quadros por
//! montagem; ao terminar, as imagens trocam de papel no mesmo quadro. Parâmetros (câmera, m_lim)
//! são congelados no início de cada montagem. Sem nada mudando, a luz não resolvida ainda faz
//! até `Tuning::unresolved_accum_max` montagens com jitter diferente e acumula a média (converge
//! para a integral sem viés) e depois PARA (custo zero com a câmera parada); o campo de extinção
//! é determinístico e só é refeito quando a câmera anda. Montagem URGENTE (inteira no quadro):
//! primeiro uso, poeira ligada/desligada, tabela/resolução/step_scale trocados, salto grande de
//! câmera (> metade de `d_ref`) ou de m_lim (> 1 mag).
//!
//! `d_ref` = distância da câmera à caixa do disco galáctico (|x|, |y| ≤ 20 kpc, |z| ≤ 300 pc),
//! no mínimo 100 pc: a escala em que a luz e a poeira vistas mudam quando a câmera anda.

use std::time::Instant;

use anyhow::{bail, Result};
use ash::vk;
use glam::{DVec3, Mat3, Vec3};

use crate::gpu::{Gpu, MemKind};

/// Formato do campo de extinção: R16F (metade da memória e da banda na amostragem pelas estrelas;
/// erro de quantização ≤ 0.05% em A_V, i.e. ≤ 0.0015 mag em A_V = 3) se a GPU tem
/// `shaderStorageImageExtendedFormats`; senão R32F.
const FIELD_FORMAT_16: vk::Format = vk::Format::R16_SFLOAT;
const FIELD_FORMAT_32: vk::Format = vk::Format::R32_SFLOAT;
pub(crate) const CUBE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const FAINT_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;

/// Coordenada de profundidade do campo: s0 (pc), H (pc), β, e |z| máximo do termo de altura
/// (= `SKY_FIELD_ZC` de sky.glsl: acima de 2 kpc não há poeira, as fatias não são gastas ali).
const FIELD_S0: f64 = 50.0;
const FIELD_H: f64 = 50.0;
const FIELD_BETA: f64 = 1.0;
const FIELD_ZC: f64 = 2000.0;
/// d_ref (pc) até onde o cubemap usa a resolução base; além, F cresce ∝ d_ref (medido, p95 ≤ 3% com
/// poeira: F = 256 basta com d_ref ≲ 10 kpc, 512 em 23 kpc (30 kpc do centro), 2048 em 86 kpc
/// (100 kpc); 1024 em 86 kpc dá p95 4%). F = 512 de 16 a 32 kpc, 1024 até 64, 2048 além.
const CUBE_REF_DIST: f64 = 16000.0;
const ROOT_HALF: f64 = sv_core::octree::ROOT_HALF;
/// Mapa de detalhe: abertura (por eixo) em relação à tela na montagem, para a vista girar um pouco
/// sem sair dele; texels de transição para o cubemap na borda (= PATCH_BLEND de
/// unresolved_draw.frag); zoom (texel em px / `patch_px`) a partir do qual ele é remontado.
const PATCH_MARGIN: f32 = 1.2;
const PATCH_BLEND: f32 = 16.0;
const PATCH_ZOOM: f32 = 1.5;
/// Montagem nova do mapa de detalhe: prévias com texel PATCH_PREVIEW ×, depois metade disso... até a
/// resolução cheia (custos 1/16, 1/4, 1), cada uma desenhada enquanto a seguinte é montada.
const PATCH_PREVIEW: u32 = 4;

/// Resoluções e agenda dos mapas (subconjunto de `Tuning`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SkyTuning {
    pub field_res: u32,
    pub field_slices: u32,
    pub field_substeps: u32,
    pub cube_res: u32,
    pub cube_res_max: u32,
    pub max_steps: u32,
    pub update_frames: u32,
    pub accum_max: u32,
    pub move_frac: f32,
    pub budget_ms: f32,
    pub patch_px: f32,
}

/// Entradas do quadro.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SkyInputs {
    pub cam: DVec3,
    pub m_lim: f32,
    pub dust: bool,
    pub unresolved: bool,
    pub step_scale: f32,
    /// Rotação mundo → câmera do passe de tela cheia, distância focal (px) e tamanho da tela (px).
    pub view: Mat3,
    pub focal: f32,
    pub screen: [f32; 2],
}

/// O que foi feito no quadro + idade dos mapas (vai para `RenderStats`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SkyReport {
    pub field_rows: u32,
    pub cube_rows: u32,
    pub field_age_frames: u64,
    pub cube_age_frames: u64,
    pub cube_age_ms: f32,
    pub cube_accum: u32,
    pub cube_urgent: bool,
    pub field_urgent: bool,
    pub bytes: u64,
    pub cube_res: u32,
    /// Texels do mapa de detalhe desenhado ([0, 0] = só o cubemap).
    pub patch_res: [u32; 2],
    /// Trabalho do quadro para `feedback`: [linhas do campo, linhas do cubemap, blocos do mapa].
    pub work: [u32; 3],
}

struct SkyImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    /// View de amostragem (3D, CUBE ou 2D).
    sample: vk::ImageView,
    /// View de escrita (3D ou 2D_ARRAY); = `sample` quando é a mesma.
    storage: vk::ImageView,
    bytes: u64,
}

impl SkyImage {
    fn null() -> Self {
        SkyImage {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            sample: vk::ImageView::null(),
            storage: vk::ImageView::null(),
            bytes: 0,
        }
    }

    fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            if self.image != vk::Image::null() {
                if self.storage != self.sample {
                    gpu.device.destroy_image_view(self.storage, None);
                }
                gpu.device.destroy_image_view(self.sample, None);
                gpu.device.destroy_image(self.image, None);
                gpu.device.free_memory(self.memory, None);
            }
        }
        *self = SkyImage::null();
    }
}

#[derive(Clone, Copy, Debug)]
struct FieldSnap {
    cam: DVec3,
    p0: [f32; 4],
    w_max: f32,
    frame: u64,
}

struct FieldBuild {
    snap: FieldSnap,
    rows_done: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CubeKey {
    dust: bool,
    step_scale: f32,
    table_ver: u64,
    max_steps: u32,
}

#[derive(Clone, Copy, Debug)]
struct CubeSnap {
    cam: DVec3,
    m_lim: f32,
    key: CubeKey,
    /// Montagens acumuladas nesta imagem (≥ 1).
    n: u32,
    frame: u64,
    time: Instant,
}

struct CubeBuild {
    snap: CubeSnap,
    /// Montagens já acumuladas na frente que esta montagem continua (0 = montagem nova).
    n_prev: u32,
    rows_done: u32,
}

/// Vista de um mapa de detalhe: rotação mundo → câmera do mapa (ortonormal), tangentes das
/// meias-aberturas, distância focal (px) da montagem, texels usados (W, H; ≤ os da imagem) e fator
/// do texel em relação à resolução cheia (1 = cheia; > 1 = prévia).
#[derive(Clone, Copy, Debug)]
struct PatchView {
    view: Mat3,
    ext: [f32; 2],
    focal: f32,
    dim: (u32, u32),
    coarse: u32,
}

impl PatchView {
    /// Mapa centrado na vista atual cobrindo a imagem `full` (texel = `px` pixels da tela no
    /// centro); a prévia cobre a mesma região com 1/coarse dos texels por eixo.
    fn new(inp: &SkyInputs, full: (u32, u32), px: f32, coarse: u32) -> PatchView {
        let ext = [0.5 * full.0 as f32 * px / inp.focal, 0.5 * full.1 as f32 * px / inp.focal];
        let dim = (full.0.div_ceil(coarse), full.1.div_ceil(coarse));
        // view_mid (rastro) é a média de duas rotações: reortonormaliza.
        let view = Mat3::from_quat(glam::Quat::from_mat3(&inp.view).normalize());
        PatchView { view, ext, focal: inp.focal, dim, coarse }
    }

    /// A tela atual cabe no mapa fora da faixa de transição (os cantos bastam: as bordas da tela
    /// são grandes círculos, retas na gnômica) e o texel não passou de PATCH_ZOOM × o da montagem.
    /// Blocos 8×8 (unidade de montagem: o orçamento anda de bloco em bloco).
    fn tiles(&self) -> u32 {
        self.dim.0.div_ceil(8) * self.dim.1.div_ceil(8)
    }

    fn fits(&self, inp: &SkyInputs) -> bool {
        let m = self.view * inp.view.transpose();
        let inner = |e: f32, d: u32| e * (1.0 - (PATCH_BLEND + 1.0) / (0.5 * d as f32));
        let lim = [inner(self.ext[0], self.dim.0), inner(self.ext[1], self.dim.1)];
        let (hw, hh) = (0.5 * inp.screen[0], 0.5 * inp.screen[1]);
        inp.focal <= PATCH_ZOOM * self.focal
            && [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter().all(|&(sx, sy)| {
                let p = m * Vec3::new(sx * hw, sy * hh, -inp.focal);
                p.z < 0.0 && (p.x / -p.z).abs() <= lim[0] && (p.y / -p.z).abs() <= lim[1]
            })
    }
}

struct PatchBuild {
    snap: CubeSnap,
    view: PatchView,
    n_prev: u32,
    /// Blocos 8×8 já montados (ordem: linha de blocos a linha de blocos).
    tiles_done: u32,
}

/// Texels do mapa de detalhe para a tela `screen` (múltiplos de 8; 8×8 sem mapa de detalhe, para o
/// conjunto de descritores do passe de tela cheia ter sempre uma imagem).
fn patch_dim_for(px: f32, screen: (u32, u32)) -> (u32, u32) {
    if px <= 0.0 || screen.0 == 0 || screen.1 == 0 {
        return (8, 8);
    }
    let side = |s: u32| ((s as f32 * PATCH_MARGIN / px.max(0.25)).ceil() as u32).div_ceil(8).clamp(1, 1024) * 8;
    (side(screen.0), side(screen.1))
}

pub(crate) struct Sky {
    pub field_sample_layout: vk::DescriptorSetLayout,
    field_store_layout: vk::DescriptorSetLayout,
    cube_comp_set_layout: vk::DescriptorSetLayout,
    cube_draw_set_layout: vk::DescriptorSetLayout,
    probe_set_layout: vk::DescriptorSetLayout,
    field_pl: vk::PipelineLayout,
    cube_pl: vk::PipelineLayout,
    patch_pl: vk::PipelineLayout,
    draw_pl: vk::PipelineLayout,
    probe_pl: vk::PipelineLayout,
    field_pipe: vk::Pipeline,
    cube_pipe: vk::Pipeline,
    patch_pipe: vk::Pipeline,
    draw_pipe: vk::Pipeline,
    probe_pipe: vk::Pipeline,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,

    field: [SkyImage; 2],
    cube: [SkyImage; 2],
    patch: [SkyImage; 2],
    faint: SkyImage,
    field_sample_sets: [vk::DescriptorSet; 2],
    field_store_sets: [vk::DescriptorSet; 2],
    /// [i]: escreve na imagem i, lê a anterior (acumulação) da 1 − i.
    cube_comp_sets: [vk::DescriptorSet; 2],
    patch_comp_sets: [vk::DescriptorSet; 2],
    /// [frente do cubemap][frente do mapa de detalhe].
    draw_sets: [[vk::DescriptorSet; 2]; 2],
    probe_sets: [vk::DescriptorSet; 2],
    field_format: vk::Format,
    /// (N, K, F) das imagens atuais.
    res: (u32, u32, u32),

    field_front: usize,
    field_snap: Option<FieldSnap>,
    field_build: Option<FieldBuild>,
    cube_front: usize,
    cube_snap: Option<CubeSnap>,
    cube_build: Option<CubeBuild>,
    /// Texels do mapa de detalhe (W, H) das imagens atuais.
    patch_dim: (u32, u32),
    patch_front: usize,
    patch_snap: Option<(CubeSnap, PatchView)>,
    patch_build: Option<PatchBuild>,
    /// Mapa de detalhe que o passe de tela cheia deste quadro usa.
    patch_draw: Option<PatchView>,
    table_ver: u64,
    table_set: bool,
    /// Subpassos do campo usados na imagem atual (mudou → refaz).
    field_substeps: u32,
    /// Custo estimado (ms de GPU) por unidade de montagem: [linha do campo, linha do cubemap, bloco
    /// 8×8 do mapa de detalhe] (ver `feedback`).
    ms_per_row: [f64; 3],
}

/// Distância de referência (pc) para "a câmera andou": distância à caixa do disco, ≥ 100 pc.
pub(crate) fn d_ref(cam: DVec3) -> f64 {
    let ext = DVec3::new(20000.0, 20000.0, 300.0);
    (cam.abs() - ext).max(DVec3::ZERO).length().max(100.0)
}

/// Parâmetros do campo para uma câmera: (P0, W_max).
fn field_params(cam: DVec3) -> ([f32; 4], f64) {
    let s_hi = (cam.abs() + DVec3::splat(ROOT_HALF)).length();
    let zc = cam.z.clamp(-FIELD_ZC, FIELD_ZC);
    let w_max = (1.0 + s_hi / FIELD_S0).ln() + FIELD_BETA * ((zc.abs() / FIELD_H).asinh() + (FIELD_ZC / FIELD_H).asinh());
    ([(zc / FIELD_H).asinh() as f32, (1.0 / FIELD_H) as f32, (1.0 / FIELD_S0) as f32, FIELD_BETA as f32], w_max)
}

fn check_format(gpu: &Gpu, f: vk::Format, need: vk::FormatFeatureFlags) -> Result<()> {
    let p = unsafe { gpu.instance.get_physical_device_format_properties(gpu.pdev, f) };
    if !p.optimal_tiling_features.contains(need) {
        bail!("{f:?} não suporta {need:?} nesta GPU");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn create_image(
    gpu: &Gpu,
    ty: vk::ImageType,
    format: vk::Format,
    extent: vk::Extent3D,
    layers: u32,
    flags: vk::ImageCreateFlags,
    usage: vk::ImageUsageFlags,
    sample_view: vk::ImageViewType,
    storage_view: Option<vk::ImageViewType>,
) -> Result<SkyImage> {
    unsafe {
        let d = &gpu.device;
        let info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = d.create_image(&info, None)?;
        let req = d.get_image_memory_requirements(image);
        let ty_idx = gpu.memory_type_for(req.memory_type_bits, req.size, MemKind::Device)?;
        let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty_idx), None)?;
        d.bind_image_memory(image, memory, 0)?;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        };
        let view = |vt: vk::ImageViewType| {
            d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vt).format(format).subresource_range(range), None)
        };
        let sample = view(sample_view)?;
        let storage = match storage_view {
            Some(vt) if vt != sample_view => view(vt)?,
            _ => sample,
        };
        Ok(SkyImage { image, memory, sample, storage, bytes: req.size })
    }
}

fn full_range(layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers }
}

/// Barreira de layout de imagem com todas as camadas (synchronization2), em comandos avulsos.
unsafe fn layout_barrier(d: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, layers: u32, old: vk::ImageLayout, new: vk::ImageLayout) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let b = [vk::ImageMemoryBarrier2::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(full_range(layers))];
    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
}

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}

fn binding(b: u32, ty: vk::DescriptorType, stages: vk::ShaderStageFlags) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(ty).descriptor_count(1).stage_flags(stages)
}

impl Sky {
    pub fn new(gpu: &Gpu, hdr_format: vk::Format) -> Result<Sky> {
        use vk::DescriptorType as T;
        use vk::FormatFeatureFlags as FF;
        use vk::ShaderStageFlags as St;
        let need = FF::STORAGE_IMAGE | FF::SAMPLED_IMAGE_FILTER_LINEAR;
        let field16 = gpu.storage_image_ext_formats && check_format(gpu, FIELD_FORMAT_16, need).is_ok();
        let field_format = if field16 { FIELD_FORMAT_16 } else { FIELD_FORMAT_32 };
        check_format(gpu, field_format, need)?;
        check_format(gpu, CUBE_FORMAT, FF::STORAGE_IMAGE | FF::SAMPLED_IMAGE_FILTER_LINEAR)?;
        check_format(gpu, FAINT_FORMAT, FF::SAMPLED_IMAGE_FILTER_LINEAR)?;
        let d = &gpu.device;
        unsafe {
            let mk = |b: &[vk::DescriptorSetLayoutBinding]| d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(b), None);
            let field_sample_layout = mk(&[binding(0, T::COMBINED_IMAGE_SAMPLER, St::VERTEX | St::FRAGMENT | St::COMPUTE)])?;
            let field_store_layout = mk(&[binding(0, T::STORAGE_IMAGE, St::COMPUTE)])?;
            let cube_comp_set_layout = mk(&[
                binding(0, T::COMBINED_IMAGE_SAMPLER, St::COMPUTE),
                binding(1, T::STORAGE_IMAGE, St::COMPUTE),
                binding(2, T::STORAGE_IMAGE, St::COMPUTE),
            ])?;
            let cube_draw_set_layout = mk(&[binding(0, T::COMBINED_IMAGE_SAMPLER, St::FRAGMENT), binding(1, T::COMBINED_IMAGE_SAMPLER, St::FRAGMENT)])?;
            let probe_set_layout = mk(&[binding(0, T::COMBINED_IMAGE_SAMPLER, St::COMPUTE), binding(1, T::STORAGE_BUFFER, St::COMPUTE)])?;
            let pl = |set: vk::DescriptorSetLayout, stage: vk::ShaderStageFlags, size: u32| {
                let sets = [set];
                let push = [vk::PushConstantRange { stage_flags: stage, offset: 0, size }];
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None)
            };
            let field_pl = pl(field_store_layout, St::COMPUTE, 64)?;
            let cube_pl = pl(cube_comp_set_layout, St::COMPUTE, 48)?;
            // Mesmo layout de conjunto (amostrador da tabela + destino + anterior), imagens 2D.
            let patch_pl = pl(cube_comp_set_layout, St::COMPUTE, 96)?;
            let draw_pl = pl(cube_draw_set_layout, St::FRAGMENT, 128)?;
            let probe_pl = pl(probe_set_layout, St::COMPUTE, 48)?;
            let field_pipe = gpu.create_compute_pipeline(field_pl, if field16 { spv!("ext_field.comp") } else { spv!("ext_field.comp.r32f") })?;
            let cube_pipe = gpu.create_compute_pipeline(cube_pl, spv!("unresolved.comp"))?;
            let patch_pipe = gpu.create_compute_pipeline(patch_pl, spv!("unresolved.comp.patch"))?;
            let probe_pipe = gpu.create_compute_pipeline(probe_pl, spv!("ext_probe.comp"))?;
            let draw_pipe = gpu.create_pipeline(
                draw_pl,
                spv!("composite.vert"),
                spv!("unresolved_draw.frag"),
                &[],
                &[],
                vk::PrimitiveTopology::TRIANGLE_LIST,
                // Sem blending: é o 1º desenho do quadro e substitui o clear do alvo HDR (load op
                // DONT_CARE), então custa só a escrita (RGBA32F a 2560×1440: ~0.2 ms em vez de ~0.65).
                None,
                vk::ColorComponentFlags::RGBA,
                hdr_format,
            )?;
            let sizes = [
                vk::DescriptorPoolSize { ty: T::COMBINED_IMAGE_SAMPLER, descriptor_count: 16 },
                vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: 10 },
                vk::DescriptorPoolSize { ty: T::STORAGE_BUFFER, descriptor_count: 2 },
            ];
            let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(14).pool_sizes(&sizes), None)?;
            let alloc2 = |l: vk::DescriptorSetLayout| -> Result<[vk::DescriptorSet; 2]> {
                let ls = [l, l];
                let v = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&ls))?;
                Ok([v[0], v[1]])
            };
            let field_sample_sets = alloc2(field_sample_layout)?;
            let field_store_sets = alloc2(field_store_layout)?;
            let cube_comp_sets = alloc2(cube_comp_set_layout)?;
            let patch_comp_sets = alloc2(cube_comp_set_layout)?;
            let draw_sets = [alloc2(cube_draw_set_layout)?, alloc2(cube_draw_set_layout)?];
            let probe_sets = alloc2(probe_set_layout)?;
            let sampler = d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(0.0),
                None,
            )?;
            Ok(Sky {
                field_sample_layout,
                field_store_layout,
                cube_comp_set_layout,
                cube_draw_set_layout,
                probe_set_layout,
                field_pl,
                cube_pl,
                patch_pl,
                draw_pl,
                probe_pl,
                field_pipe,
                field_format,
                cube_pipe,
                patch_pipe,
                draw_pipe,
                probe_pipe,
                pool,
                sampler,
                field: [SkyImage::null(), SkyImage::null()],
                cube: [SkyImage::null(), SkyImage::null()],
                patch: [SkyImage::null(), SkyImage::null()],
                faint: SkyImage::null(),
                field_sample_sets,
                field_store_sets,
                cube_comp_sets,
                patch_comp_sets,
                draw_sets,
                probe_sets,
                res: (0, 0, 0),
                field_front: 0,
                field_snap: None,
                field_build: None,
                cube_front: 0,
                cube_snap: None,
                cube_build: None,
                patch_dim: (0, 0),
                patch_front: 0,
                patch_snap: None,
                patch_build: None,
                patch_draw: None,
                table_ver: 0,
                table_set: false,
                field_substeps: 0,
                ms_per_row: [0.006, 0.005, 0.00125],
            })
        }
    }

    pub fn bytes(&self) -> u64 {
        self.field.iter().chain(self.cube.iter()).chain(self.patch.iter()).map(|i| i.bytes).sum::<u64>() + self.faint.bytes
    }

    /// Lado F do cubemap para a câmera: `cube_res` perto da galáxia, dobrando (até `cube_res_max`)
    /// conforme a galáxia encolhe no céu (F ∝ d_ref, F = cube_res em d_ref ≤ CUBE_REF_DIST), com
    /// histerese de 25% para descer. Mudar F recria o cubemap (espera a GPU, montagem urgente).
    fn cube_res_for(&self, cam: Option<DVec3>, t: &SkyTuning) -> u32 {
        let base = t.cube_res.clamp(8, 4096) / 8 * 8; // unresolved.comp: F múltiplo de 8
        let max = t.cube_res_max.clamp(base, 4096);
        let cur = self.res.2;
        let on_ladder = cur >= base && cur <= max && cur % base == 0 && (cur / base).is_power_of_two();
        let Some(cam) = cam else { return if on_ladder { cur } else { base } };
        let x = base as f64 * d_ref(cam) / CUBE_REF_DIST;
        let mut target = base;
        while (target as f64) < x && target < max {
            target = (target * 2).min(max);
        }
        if !on_ladder || target > cur || x < 0.5 * cur as f64 / 1.25 {
            target
        } else {
            cur
        }
    }

    /// (Re)cria as imagens se as resoluções mudaram (espera a GPU; zera e invalida os mapas).
    /// `cam`: posição da câmera, para a resolução adaptativa do cubemap; `screen`: tamanho da tela
    /// (px), para o mapa de detalhe.
    pub fn ensure_res(&mut self, gpu: &Gpu, pool: vk::CommandPool, t: &SkyTuning, cam: Option<DVec3>, screen: (u32, u32)) -> Result<()> {
        let want = (t.field_res.clamp(8, 2048), t.field_slices.clamp(4, 2048), self.cube_res_for(cam, t));
        let want_patch = patch_dim_for(t.patch_px, screen);
        if t.field_substeps != self.field_substeps {
            // Mesma imagem, outra qualidade de integração: refaz o campo (montagem urgente).
            self.field_substeps = t.field_substeps;
            self.field_snap = None;
            self.field_build = None;
        }
        if want == self.res && want_patch == self.patch_dim && self.faint.image != vk::Image::null() {
            return Ok(());
        }
        unsafe { gpu.device.device_wait_idle()? };
        let (n, k, f) = want;
        let new_field = (want.0, want.1) != (self.res.0, self.res.1);
        let new_cube = want.2 != self.res.2;
        let new_patch = want_patch != self.patch_dim;
        if new_field || new_cube || new_patch {
            use vk::ImageUsageFlags as U;
            let mut imgs: Vec<(vk::Image, u32)> = Vec::new();
            for i in 0..2 {
                if new_field {
                    self.field[i].destroy(gpu);
                    self.field[i] = create_image(
                        gpu,
                        vk::ImageType::TYPE_3D,
                        self.field_format,
                        vk::Extent3D { width: n + 2, height: n + 2, depth: k },
                        1,
                        vk::ImageCreateFlags::empty(),
                        U::STORAGE | U::SAMPLED | U::TRANSFER_DST,
                        vk::ImageViewType::TYPE_3D,
                        None,
                    )?;
                    imgs.push((self.field[i].image, 1));
                }
                if new_cube {
                    self.cube[i].destroy(gpu);
                    self.cube[i] = create_image(
                        gpu,
                        vk::ImageType::TYPE_2D,
                        CUBE_FORMAT,
                        vk::Extent3D { width: f, height: f, depth: 1 },
                        6,
                        vk::ImageCreateFlags::CUBE_COMPATIBLE,
                        U::STORAGE | U::SAMPLED | U::TRANSFER_DST,
                        vk::ImageViewType::CUBE,
                        Some(vk::ImageViewType::TYPE_2D_ARRAY),
                    )?;
                    imgs.push((self.cube[i].image, 6));
                }
                if new_patch {
                    self.patch[i].destroy(gpu);
                    self.patch[i] = create_image(
                        gpu,
                        vk::ImageType::TYPE_2D,
                        CUBE_FORMAT,
                        vk::Extent3D { width: want_patch.0, height: want_patch.1, depth: 1 },
                        1,
                        vk::ImageCreateFlags::empty(),
                        U::STORAGE | U::SAMPLED | U::TRANSFER_DST,
                        vk::ImageViewType::TYPE_2D,
                        None,
                    )?;
                    imgs.push((self.patch[i].image, 1));
                }
            }
            gpu.one_shot(pool, |cmd| unsafe {
                for &(img, layers) in &imgs {
                    layout_barrier(&gpu.device, cmd, img, layers, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                    gpu.device.cmd_clear_color_image(
                        cmd,
                        img,
                        vk::ImageLayout::GENERAL,
                        &vk::ClearColorValue { float32: [0.0; 4] },
                        &[full_range(layers)],
                    );
                }
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                gpu.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            })?;
            // Custo por linha ∝ texels por linha.
            if self.res.0 > 0 && new_field {
                self.ms_per_row[0] *= (n + 2) as f64 / (self.res.0 + 2) as f64;
            }
            if self.res.2 > 0 && new_cube {
                self.ms_per_row[1] *= f as f64 / self.res.2 as f64;
            }
            self.res = want;
            if new_field {
                self.field_snap = None;
                self.field_build = None;
            }
            if new_cube {
                self.cube_snap = None;
                self.cube_build = None;
            }
            if new_patch {
                self.patch_dim = want_patch;
                self.patch_snap = None;
                self.patch_build = None;
                self.patch_draw = None;
            }
        }
        if self.faint.image == vk::Image::null() {
            // Tabela provisória (zeros) até o app chamar set_unresolved_table.
            self.upload_table(gpu, pool, &[[0.0; 4]; 2], 2, 1)?;
            self.table_set = false;
        }
        self.write_sets(gpu);
        Ok(())
    }

    fn write_sets(&self, gpu: &Gpu) {
        let img = |view: vk::ImageView, layout: vk::ImageLayout| [vk::DescriptorImageInfo { sampler: self.sampler, image_view: view, image_layout: layout }];
        let g = vk::ImageLayout::GENERAL;
        unsafe {
            for i in 0..2 {
                let fs = img(self.field[i].sample, g);
                let fst = img(self.field[i].storage, g);
                let faint = img(self.faint.sample, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                let dst = img(self.cube[i].storage, g);
                let prev = img(self.cube[1 - i].storage, g);
                let cs = img(self.cube[i].sample, g);
                let pdst = img(self.patch[i].storage, g);
                let pprev = img(self.patch[1 - i].storage, g);
                let ps = [img(self.patch[0].sample, g), img(self.patch[1].sample, g)];
                fn w<'a>(set: vk::DescriptorSet, b: u32, ty: vk::DescriptorType, info: &'a [vk::DescriptorImageInfo]) -> vk::WriteDescriptorSet<'a> {
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b).descriptor_type(ty).image_info(info)
                }
                use vk::DescriptorType as T;
                let writes = [
                    w(self.field_sample_sets[i], 0, T::COMBINED_IMAGE_SAMPLER, &fs),
                    w(self.field_store_sets[i], 0, T::STORAGE_IMAGE, &fst),
                    w(self.cube_comp_sets[i], 0, T::COMBINED_IMAGE_SAMPLER, &faint),
                    w(self.cube_comp_sets[i], 1, T::STORAGE_IMAGE, &dst),
                    w(self.cube_comp_sets[i], 2, T::STORAGE_IMAGE, &prev),
                    w(self.patch_comp_sets[i], 0, T::COMBINED_IMAGE_SAMPLER, &faint),
                    w(self.patch_comp_sets[i], 1, T::STORAGE_IMAGE, &pdst),
                    w(self.patch_comp_sets[i], 2, T::STORAGE_IMAGE, &pprev),
                    w(self.draw_sets[i][0], 0, T::COMBINED_IMAGE_SAMPLER, &cs),
                    w(self.draw_sets[i][0], 1, T::COMBINED_IMAGE_SAMPLER, &ps[0]),
                    w(self.draw_sets[i][1], 0, T::COMBINED_IMAGE_SAMPLER, &cs),
                    w(self.draw_sets[i][1], 1, T::COMBINED_IMAGE_SAMPLER, &ps[1]),
                    w(self.probe_sets[i], 0, T::COMBINED_IMAGE_SAMPLER, &fs),
                ];
                gpu.device.update_descriptor_sets(&writes, &[]);
            }
        }
    }

    /// Envia a tabela da luz não resolvida (RGBA, `width` × `height`) para uma textura RGBA32F
    /// (filtro linear, CLAMP_TO_EDGE). Espera a GPU.
    pub fn upload_table(&mut self, gpu: &Gpu, pool: vk::CommandPool, data: &[[f32; 4]], width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 || data.len() < (width * height) as usize {
            bail!("tabela da luz não resolvida: {} texels para {width}x{height}", data.len());
        }
        unsafe { gpu.device.device_wait_idle()? };
        self.faint.destroy(gpu);
        self.faint = create_image(
            gpu,
            vk::ImageType::TYPE_2D,
            FAINT_FORMAT,
            vk::Extent3D { width, height, depth: 1 },
            1,
            vk::ImageCreateFlags::empty(),
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageViewType::TYPE_2D,
            None,
        )?;
        let bytes = (width * height) as u64 * 16;
        let mut staging = gpu.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC, MemKind::Staging)?;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, staging.ptr, bytes as usize) };
        let image = self.faint.image;
        let src = staging.buffer;
        let r = gpu.one_shot(pool, |cmd| unsafe {
            layout_barrier(&gpu.device, cmd, image, 1, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let region = [vk::BufferImageCopy::default()
                .image_subresource(crate::gpu::COLOR_LAYERS)
                .image_extent(vk::Extent3D { width, height, depth: 1 })];
            gpu.device.cmd_copy_buffer_to_image(cmd, src, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region);
            layout_barrier(&gpu.device, cmd, image, 1, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        });
        gpu.destroy_buffer(&mut staging);
        r?;
        self.table_ver += 1;
        self.table_set = true;
        if self.res != (0, 0, 0) {
            self.write_sets(gpu);
        }
        Ok(())
    }

    /// Conjunto (set 1 das estrelas) com a frente do campo de extinção.
    pub fn field_set(&self) -> vk::DescriptorSet {
        self.field_sample_sets[self.field_front]
    }

    /// sky0/sky1/sky2 do UBO das estrelas para a câmera `cam` (fechamento do obturador).
    pub fn ubo(&self, cam: DVec3, dust: bool) -> [[f32; 4]; 3] {
        match (dust, self.field_snap) {
            (true, Some(s)) => {
                let off = (cam - s.cam).as_vec3();
                [
                    [off.x, off.y, off.z, 1.0],
                    s.p0,
                    [s.cam.z as f32, 1.0 / s.w_max, self.res.1 as f32, self.res.0 as f32],
                ]
            }
            _ => [[0.0; 4], [0.0, 1.0, 1.0, 0.0], [0.0, 1.0, self.res.1 as f32, self.res.0 as f32]],
        }
    }

    /// Tempo de GPU medido (timestamps) das montagens de um quadro já terminado, com o trabalho que
    /// ele fez: corrige o custo estimado por unidade (média geométrica móvel). As montagens rodam
    /// concorrentes (sem barreira entre elas), então só a soma é medida; com mais de uma no mesmo
    /// quadro, a correção vai para todas.
    pub fn feedback(&mut self, work: [u32; 3], ms: f32) {
        let pred: f64 = (0..3).map(|i| self.ms_per_row[i] * work[i] as f64).sum();
        if pred <= 0.0 || !(ms > 0.0) {
            return;
        }
        // macOS (MoltenVK / KosmicKrisp): a GPU da Apple só marca tempo nas fronteiras dos encoders
        // do Metal, e boa parte das leituras entre dispatches de compute volta ~0 mesmo com centenas
        // de ms de trabalho. Aceitas como estão, derrubam o custo estimado e o orçamento manda
        // montagens inteiras num quadro (segundos de GPU, a máquina toda trava). Lá, leitura abaixo
        // de 1/5 da previsão é tratada como inválida: o custo só decai devagar (1% por quadro) e as
        // leituras válidas o corrigem.
        if cfg!(target_os = "macos") && (ms as f64) < 0.2 * pred {
            for (i, &r) in work.iter().enumerate() {
                if r > 0 {
                    self.ms_per_row[i] = (self.ms_per_row[i] * 0.99).clamp(1e-6, 10.0);
                }
            }
            return;
        }
        let k = (ms as f64 / pred).clamp(0.1, 10.0).sqrt();
        for (i, &r) in work.iter().enumerate() {
            if r > 0 {
                self.ms_per_row[i] = (self.ms_per_row[i] * k).clamp(1e-6, 10.0);
            }
        }
    }

    /// Há uma frente de luz não resolvida válida para desenhar.
    pub fn can_draw_unresolved(&self, inp: &SkyInputs) -> bool {
        inp.unresolved && self.table_set && self.cube_snap.is_some()
    }

    /// Decide e grava as montagens do quadro (compute), com as barreiras. Escreve os timestamps
    /// `q_field` (depois do campo) e `q_cube` (depois da luz não resolvida).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        gpu: &Gpu,
        cmd: vk::CommandBuffer,
        frame: u64,
        inp: &SkyInputs,
        t: &SkyTuning,
        qpool: vk::QueryPool,
        q_field: u32,
        q_cube: u32,
    ) -> SkyReport {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let d = &gpu.device;
        let mut rep = SkyReport::default();
        let (n, k, f) = self.res;
        let frames = t.update_frames.max(1);
        let dref = d_ref(inp.cam);

        // ---- Campo de extinção: o que fazer.
        let mut field_rows = (0u32, 0u32); // (primeira, quantas)
        if inp.dust {
            let total = n + 2;
            let teleport = self.field_snap.is_none_or(|s| (inp.cam - s.cam).length() > 0.5 * dref);
            if teleport {
                rep.field_urgent = true;
                let (p0, w_max) = field_params(inp.cam);
                self.field_build = Some(FieldBuild { snap: FieldSnap { cam: inp.cam, p0, w_max: w_max as f32, frame }, rows_done: 0 });
            } else if self.field_build.is_none() {
                let s = self.field_snap.unwrap();
                if (inp.cam - s.cam).length() > 2e-3 * dref {
                    let (p0, w_max) = field_params(inp.cam);
                    self.field_build = Some(FieldBuild { snap: FieldSnap { cam: inp.cam, p0, w_max: w_max as f32, frame }, rows_done: 0 });
                }
            }
            if let Some(b) = &self.field_build {
                field_rows = (b.rows_done, total - b.rows_done); // ajustado ao orçamento abaixo
            }
        }

        // ---- Luz não resolvida: o que fazer.
        let mut cube_rows = (0u32, 0u32);
        let mut cube_n_prev = 0u32;
        if inp.unresolved && self.table_set {
            let total = 6 * f;
            let key = CubeKey { dust: inp.dust, step_scale: inp.step_scale, table_ver: self.table_ver, max_steps: t.max_steps };
            let fresh = |cam: DVec3, m_lim: f32| CubeSnap { cam, m_lim, key, n: 1, frame, time: Instant::now() };
            let invalid = self.cube_snap.is_none_or(|s| s.key != key || (inp.cam - s.cam).length() > 0.5 * dref || (inp.m_lim - s.m_lim).abs() > 1.0);
            if invalid {
                rep.cube_urgent = true;
                self.cube_build = Some(CubeBuild { snap: fresh(inp.cam, inp.m_lim), n_prev: 0, rows_done: 0 });
            } else {
                let s = self.cube_snap.unwrap();
                if let Some(b) = &self.cube_build {
                    if b.snap.key != key || (inp.m_lim - b.snap.m_lim).abs() > 0.25 || (inp.cam - b.snap.cam).length() > 0.5 * dref {
                        self.cube_build = None;
                    }
                }
                if self.cube_build.is_none() {
                    let moved = (inp.cam - s.cam).length() > t.move_frac as f64 * dref;
                    if moved || (inp.m_lim - s.m_lim).abs() > 5e-3 {
                        self.cube_build = Some(CubeBuild { snap: fresh(inp.cam, inp.m_lim), n_prev: 0, rows_done: 0 });
                    } else if s.n < t.accum_max.max(1) {
                        let mut snap = fresh(s.cam, s.m_lim);
                        snap.n = s.n + 1;
                        snap.time = s.time;
                        snap.frame = s.frame;
                        self.cube_build = Some(CubeBuild { snap, n_prev: s.n, rows_done: 0 });
                    }
                }
            }
            if let Some(b) = &self.cube_build {
                cube_rows = (b.rows_done, total - b.rows_done); // ajustado ao orçamento abaixo
                cube_n_prev = b.n_prev;
            }
        }

        // ---- Mapa de detalhe: só quando o texel do cubemap (~2/F rad no centro da face) passa de
        // `patch_px` pixels. Nunca urgente: enquanto não há um válido, o cubemap é desenhado. Vista
        // nova: prévias (texel PATCH_PREVIEW ×, depois metade...), a resolução cheia do zero, depois as
        // montagens acumuladas.
        let mut patch_tiles = (0u32, 0u32);
        let mut patch_n_prev = 0u32;
        let patch_on = inp.unresolved && self.table_set && t.patch_px > 0.0 && inp.focal * 2.0 / f as f32 > t.patch_px;
        if patch_on {
            let key = CubeKey { dust: inp.dust, step_scale: inp.step_scale, table_ver: self.table_ver, max_steps: t.max_steps };
            let fresh = |cam: DVec3, m_lim: f32| CubeSnap { cam, m_lim, key, n: 1, frame, time: Instant::now() };
            // Mesmas regras do cubemap: salto grande invalida (não desenha), passo pequeno recomeça.
            let stale = |s: &CubeSnap| s.key != key || (inp.cam - s.cam).length() > 0.5 * dref || (inp.m_lim - s.m_lim).abs() > 1.0;
            if self.patch_snap.is_some_and(|(s, _)| stale(&s)) {
                self.patch_snap = None;
            }
            if let Some(b) = &self.patch_build {
                if stale(&b.snap) || (inp.m_lim - b.snap.m_lim).abs() > 0.25 || !b.view.fits(inp) {
                    self.patch_build = None;
                }
            }
            if self.patch_build.is_none() {
                let full = self.patch_dim;
                self.patch_build = match self.patch_snap {
                    Some((s, v)) if v.fits(inp) && (inp.cam - s.cam).length() <= t.move_frac as f64 * dref && (inp.m_lim - s.m_lim).abs() <= 5e-3 => {
                        if v.coarse > 1 {
                            Some(PatchBuild { snap: fresh(s.cam, s.m_lim), view: PatchView::new(inp, full, t.patch_px, v.coarse / 2), n_prev: 0, tiles_done: 0 })
                        } else {
                            (s.n < t.accum_max.max(1)).then(|| {
                                let mut snap = fresh(s.cam, s.m_lim);
                                snap.n = s.n + 1;
                                snap.time = s.time;
                                snap.frame = s.frame;
                                PatchBuild { snap, view: v, n_prev: s.n, tiles_done: 0 }
                            })
                        }
                    }
                    _ => Some(PatchBuild { snap: fresh(inp.cam, inp.m_lim), view: PatchView::new(inp, full, t.patch_px, PATCH_PREVIEW), n_prev: 0, tiles_done: 0 }),
                };
            }
            if let Some(b) = &self.patch_build {
                patch_tiles = (b.tiles_done, b.view.tiles() - b.tiles_done);
                patch_n_prev = b.n_prev;
            }
        } else {
            self.patch_build = None;
        }

        // ---- Orçamento: montagens urgentes vão inteiras; as outras andam no máximo
        // total/update_frames unidades (linhas; blocos 8×8 no mapa de detalhe) por quadro e, juntas,
        // custam ~budget_ms (custo por unidade estimado pelos timestamps dos quadros anteriores, ver
        // `feedback`), repartido na proporção do custo que falta a cada uma (terminam juntas). Mínimo
        // por quadro: 8 linhas (um grupo de trabalho) ou 16 blocos.
        {
            let per_row = self.ms_per_row;
            let urgent = [rep.field_urgent, rep.cube_urgent, false];
            let total = [n + 2, 6 * f, self.patch_build.as_ref().map_or(0, |b| b.view.tiles())];
            let grain = [8, 8, 16];
            let rows = [&mut field_rows.1, &mut cube_rows.1, &mut patch_tiles.1];
            let need: Vec<f64> = (0..3).map(|i| if urgent[i] { 0.0 } else { per_row[i] * *rows[i] as f64 }).collect();
            let urgent_ms: f64 = (0..3).filter(|&i| urgent[i]).map(|i| per_row[i] * *rows[i] as f64).sum();
            let need_all: f64 = need.iter().sum();
            let budget = (t.budget_ms as f64 - urgent_ms).max(0.0);
            for i in 0..3 {
                if urgent[i] || *rows[i] == 0 {
                    continue;
                }
                let share = if need_all > 0.0 { budget * need[i] / need_all } else { budget };
                let r = ((share / per_row[i].max(1e-9)) as u32 / grain[i] * grain[i]).max(grain[i]);
                *rows[i] = r.min(total[i].div_ceil(frames)).min(*rows[i]);
            }
        }

        unsafe {
            let work = field_rows.1 > 0 || cube_rows.1 > 0 || patch_tiles.1 > 0;
            if work {
                // WAR/WAW: leituras dos quadros anteriores (VS/FS/CS) e escritas anteriores.
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER)
                    .src_access_mask(A::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(S::COMPUTE_SHADER)
                    .dst_access_mask(A::SHADER_STORAGE_WRITE | A::SHADER_STORAGE_READ | A::SHADER_SAMPLED_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
            if field_rows.1 > 0 {
                let back = 1 - self.field_front;
                let b = self.field_build.as_mut().unwrap();
                let p = &b.snap;
                let push: [f32; 16] = [
                    p.cam.x as f32,
                    p.cam.y as f32,
                    p.cam.z as f32,
                    n as f32,
                    p.p0[0],
                    p.p0[1],
                    p.p0[2],
                    p.p0[3],
                    p.cam.z as f32,
                    1.0 / p.w_max,
                    k as f32,
                    p.w_max,
                    field_rows.0 as f32,
                    field_rows.1 as f32,
                    t.field_substeps.max(1) as f32,
                    // Teto de passos: fatias × subpassos (com folga) + os passos de 32 pc na
                    // camada de poeira (raio no plano atravessa ~45 kpc do cubo raiz).
                    (4 * k * t.field_substeps.max(1) + 2048) as f32,
                ];
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.field_pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.field_pl, 0, &[self.field_store_sets[back]], &[]);
                d.cmd_push_constants(cmd, self.field_pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                d.cmd_dispatch(cmd, (n + 2).div_ceil(8), field_rows.1.div_ceil(8), 1);
                b.rows_done += field_rows.1;
                rep.field_rows = field_rows.1;
                if b.rows_done >= n + 2 {
                    self.field_snap = Some(b.snap);
                    self.field_front = back;
                    self.field_build = None;
                }
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, qpool, q_field);
            if cube_rows.1 > 0 {
                let back = 1 - self.cube_front;
                let b = self.cube_build.as_mut().unwrap();
                let p = &b.snap;
                #[repr(C)]
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                struct CubePush {
                    cam: [f32; 4],
                    run: [f32; 4],
                    misc: [u32; 4],
                }
                let push = CubePush {
                    cam: [p.cam.x as f32, p.cam.y as f32, p.cam.z as f32, p.m_lim],
                    run: [cube_rows.0 as f32, cube_rows.1 as f32, f as f32, p.key.step_scale],
                    misc: [p.key.max_steps.max(8), p.key.dust as u32, cube_n_prev, cube_n_prev],
                };
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.cube_pipe);
                // cube_comp_sets[back]: escreve no fundo, lê a frente (acumulação).
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.cube_pl, 0, &[self.cube_comp_sets[back]], &[]);
                d.cmd_push_constants(cmd, self.cube_pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                d.cmd_dispatch(cmd, f.div_ceil(8), cube_rows.1.div_ceil(8), 1);
                b.rows_done += cube_rows.1;
                rep.cube_rows = cube_rows.1;
                if b.rows_done >= 6 * f {
                    self.cube_snap = Some(b.snap);
                    self.cube_front = back;
                    self.cube_build = None;
                }
            }
            if patch_tiles.1 > 0 {
                let back = 1 - self.patch_front;
                let b = self.patch_build.as_mut().unwrap();
                let p = &b.snap;
                #[repr(C)]
                #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
                struct PatchPush {
                    cam: [f32; 4],
                    run: [f32; 4],
                    misc: [u32; 4],
                    rot: [[f32; 4]; 3],
                }
                let r = b.view.view.transpose(); // câmera do mapa → mundo
                let (w, h) = b.view.dim;
                let push = PatchPush {
                    cam: [p.cam.x as f32, p.cam.y as f32, p.cam.z as f32, p.m_lim],
                    run: [patch_tiles.0 as f32, patch_tiles.1 as f32, w as f32, p.key.step_scale],
                    misc: [p.key.max_steps.max(8), p.key.dust as u32, patch_n_prev, patch_n_prev],
                    rot: [r.x_axis.extend(b.view.ext[0]).into(), r.y_axis.extend(b.view.ext[1]).into(), r.z_axis.extend(h as f32).into()],
                };
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.patch_pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.patch_pl, 0, &[self.patch_comp_sets[back]], &[]);
                d.cmd_push_constants(cmd, self.patch_pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                // Um grupo por bloco; grade 2D só para não passar do limite de grupos por eixo.
                let gx = patch_tiles.1.min(65535);
                d.cmd_dispatch(cmd, gx, patch_tiles.1.div_ceil(gx), 1);
                b.tiles_done += patch_tiles.1;
                if b.tiles_done >= b.view.tiles() {
                    self.patch_snap = Some((b.snap, b.view));
                    self.patch_front = back;
                    self.patch_build = None;
                }
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, qpool, q_cube);
            if work {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .src_access_mask(A::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER)
                    .dst_access_mask(A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
        }
        if let Some(s) = self.field_snap {
            rep.field_age_frames = frame.saturating_sub(s.frame);
        }
        if let Some(s) = self.cube_snap {
            rep.cube_age_frames = frame.saturating_sub(s.frame);
            rep.cube_age_ms = s.time.elapsed().as_secs_f32() * 1e3;
            rep.cube_accum = s.n;
        }
        // Acumuladas: o menor entre o cubemap e o mapa de detalhe (quando ele é usado). O mapa conta
        // 0 enquanto é prévia ou enquanto uma montagem do zero (vista nova) está em andamento.
        self.patch_draw = if patch_on { self.patch_snap.map(|(_, v)| v) } else { None };
        if patch_on {
            let replacing = self.patch_build.as_ref().is_some_and(|b| b.n_prev == 0);
            let n = self.patch_snap.map_or(0, |(s, v)| if v.coarse > 1 || replacing { 0 } else { s.n });
            rep.cube_accum = rep.cube_accum.min(n);
        }
        rep.patch_res = self.patch_draw.map_or([0, 0], |v| [v.dim.0, v.dim.1]);
        rep.work = [field_rows.1, cube_rows.1, patch_tiles.1];
        rep.bytes = self.bytes();
        rep.cube_res = self.res.2;
        rep
    }

    /// Passe de tela cheia da luz não resolvida (dentro do dynamic rendering do alvo HDR).
    pub fn draw_unresolved(&self, gpu: &Gpu, cmd: vk::CommandBuffer, view: &Mat3, focal: f32, w: f32, h: f32, exposure: f32) {
        // câmera -> mundo = transposta de view (rotação); câmera -> câmera do mapa de detalhe.
        let m = view.transpose();
        // q3 = (1/tangentes, texels usados); 1/texels da imagem nos .w de q0, q1 (a prévia usa um canto).
        let (q, q3) = match self.patch_draw {
            Some(v) => (v.view * m, [1.0 / v.ext[0], 1.0 / v.ext[1], v.dim.0 as f32, v.dim.1 as f32]),
            None => (Mat3::IDENTITY, [0.0; 4]),
        };
        let inv = [1.0 / self.patch_dim.0.max(1) as f32, 1.0 / self.patch_dim.1.max(1) as f32];
        let push: [[f32; 4]; 8] = [
            m.x_axis.extend(0.0).into(),
            m.y_axis.extend(0.0).into(),
            m.z_axis.extend(0.0).into(),
            [focal, 0.5 * w, 0.5 * h, exposure],
            q.x_axis.extend(inv[0]).into(),
            q.y_axis.extend(inv[1]).into(),
            q.z_axis.extend(0.0).into(),
            q3,
        ];
        let d = &gpu.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.draw_pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.draw_pl, 0, &[self.draw_sets[self.cube_front][self.patch_front]], &[]);
            d.cmd_push_constants(cmd, self.draw_pl, vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::bytes_of(&push));
            d.cmd_draw(cmd, 3, 1, 0, 0);
        }
    }

    /// A_V do campo atual nos pontos `rel` (relativos à câmera `cam`), amostrado como nos vertex
    /// shaders. Espera a GPU (só para testes).
    pub fn probe(&self, gpu: &Gpu, pool: vk::CommandPool, cam: DVec3, rel: &[Vec3]) -> Result<Vec<f32>> {
        if self.field_snap.is_none() {
            bail!("campo de extinção ainda não montado (poeira desligada?)");
        }
        if rel.is_empty() {
            return Ok(Vec::new());
        }
        unsafe { gpu.device.device_wait_idle()? };
        let bytes = rel.len() as u64 * 16;
        let mut buf = gpu.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, MemKind::Readback)?;
        let pts: Vec<[f32; 4]> = rel.iter().map(|p| [p.x, p.y, p.z, 0.0]).collect();
        unsafe { std::ptr::copy_nonoverlapping(pts.as_ptr() as *const u8, buf.ptr, bytes as usize) };
        let set = self.probe_sets[self.field_front];
        let bi = [vk::DescriptorBufferInfo { buffer: buf.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        unsafe {
            gpu.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)],
                &[],
            );
        }
        let u = self.ubo(cam, true);
        let push: [f32; 12] = [u[0][0], u[0][1], u[0][2], rel.len() as f32, u[1][0], u[1][1], u[1][2], u[1][3], u[2][0], u[2][1], u[2][2], u[2][3]];
        let r = gpu.one_shot(pool, |cmd| unsafe {
            let d = &gpu.device;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.probe_pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.probe_pl, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.probe_pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
            d.cmd_dispatch(cmd, (rel.len() as u32).div_ceil(64), 1, 1);
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
        });
        let mut out = vec![[0f32; 4]; rel.len()];
        if r.is_ok() {
            unsafe { std::ptr::copy_nonoverlapping(buf.ptr, out.as_mut_ptr() as *mut u8, bytes as usize) };
        }
        gpu.destroy_buffer(&mut buf);
        r?;
        Ok(out.iter().map(|v| v[0]).collect())
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            let d = &gpu.device;
            for i in 0..2 {
                self.field[i].destroy(gpu);
                self.cube[i].destroy(gpu);
                self.patch[i].destroy(gpu);
            }
            self.faint.destroy(gpu);
            d.destroy_sampler(self.sampler, None);
            for p in [self.field_pipe, self.cube_pipe, self.patch_pipe, self.draw_pipe, self.probe_pipe] {
                d.destroy_pipeline(p, None);
            }
            for l in [self.field_pl, self.cube_pl, self.patch_pl, self.draw_pl, self.probe_pl] {
                d.destroy_pipeline_layout(l, None);
            }
            for l in [self.field_sample_layout, self.field_store_layout, self.cube_comp_set_layout, self.cube_draw_set_layout, self.probe_set_layout] {
                d.destroy_descriptor_set_layout(l, None);
            }
            d.destroy_descriptor_pool(self.pool, None);
        }
    }
}
