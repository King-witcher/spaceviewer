//! Contexto Vulkan (instância, dispositivo, fila) e utilitários de buffers, imagens e pipelines.
//! Alocação de memória direta com `vkAllocateMemory`: são poucas alocações grandes.

use std::ffi::{c_void, CStr, CString};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use ash::vk;

pub static VALIDATION_ERRORS: AtomicU32 = AtomicU32::new(0);
pub static VALIDATION_WARNINGS: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let msg = if data.is_null() || (*data).p_message.is_null() {
        std::borrow::Cow::Borrowed("(sem mensagem)")
    } else {
        CStr::from_ptr((*data).p_message).to_string_lossy()
    };
    // Mensagens GENERAL vêm do loader (ex.: layers implícitas de terceiros mal instaladas na
    // máquina) e não dizem respeito ao nosso uso da API: não contam.
    if !ty.intersects(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE) {
        log::debug!("[vulkan/loader] {msg}");
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        VALIDATION_ERRORS.fetch_add(1, Ordering::Relaxed);
        log::error!("[vulkan] {msg}");
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        VALIDATION_WARNINGS.fetch_add(1, Ordering::Relaxed);
        log::warn!("[vulkan] {msg}");
    } else {
        log::debug!("[vulkan] {msg}");
    }
    vk::FALSE
}

/// Loader do Vulkan: ligado no link fora do macOS.
#[cfg(not(target_os = "macos"))]
fn load_entry() -> Result<ash::Entry> {
    Ok(ash::Entry::linked())
}

/// Arquivo do loader do Vulkan no macOS, que a SDL3 e o ash precisam usar em comum (a SDL cria a
/// surface pelo `vkGetInstanceProcAddr` dele): `SDL_VULKAN_LIBRARY`, `$VULKAN_SDK/lib`, a instalação
/// global do Vulkan SDK (/usr/local/lib) e o Homebrew (`vulkan-loader`). O dyld não procura em
/// /usr/local/lib sozinho, por isso o caminho absoluto. `None` fora do macOS (loader ligado no link).
pub fn vulkan_library_path() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "macos")]
    {
        use std::path::PathBuf;
        if let Some(p) = std::env::var_os("SDL_VULKAN_LIBRARY") {
            return Some(p.into());
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            candidates.push(PathBuf::from(sdk).join("lib").join("libvulkan.1.dylib"));
        }
        candidates.push("/usr/local/lib/libvulkan.1.dylib".into());
        candidates.push("/opt/homebrew/lib/libvulkan.1.dylib".into());
        candidates.into_iter().find(|p| p.is_file())
    }
    #[cfg(not(target_os = "macos"))]
    None
}

#[cfg(target_os = "macos")]
fn load_entry() -> Result<ash::Entry> {
    let path = vulkan_library_path().ok_or_else(|| {
        anyhow!(
            "não encontrei o loader do Vulkan (libvulkan.1.dylib): instale o Vulkan SDK da LunarG com a \
             instalação global (/usr/local/lib), `brew install vulkan-loader molten-vk`, ou aponte \
             SDL_VULKAN_LIBRARY para o arquivo"
        )
    })?;
    log::debug!("loader Vulkan: {}", path.display());
    // SAFETY: carrega a biblioteca do loader; o ash só resolve vkGetInstanceProcAddr dela.
    unsafe { ash::Entry::load_from(&path) }.map_err(|e| anyhow!("carregando {}: {e}", path.display()))
}

/// Tipo de memória desejado para um buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemKind {
    /// VRAM, sem mapeamento.
    Device,
    /// Escrito pela CPU todo quadro e lido intensamente pela GPU (UBO, SSBO por draw, indirect):
    /// prefere DEVICE_LOCAL | HOST_VISIBLE; cai para memória de sistema.
    Dynamic,
    /// Origem de cópias (anel de staging): memória de sistema mapeada.
    Staging,
    /// Lido pela CPU (readback): prefere HOST_CACHED.
    Readback,
}

pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    /// Ponteiro do mapeamento persistente (nulo para `MemKind::Device`).
    pub ptr: *mut u8,
}

impl Buffer {
    pub fn null() -> Self {
        Buffer { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), size: 0, ptr: std::ptr::null_mut() }
    }
}

pub struct Image {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub bytes: u64,
}

pub struct Gpu {
    #[allow(dead_code)]
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub surface_loader: ash::khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub swapchain_loader: ash::khr::swapchain::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    pub device_name: String,
    pub validation_active: bool,
    /// `true` se pontos com o centro fora da tela são descartados inteiros (ALL_CLIP_PLANES);
    /// `false` se só o que cai fora é recortado (USER_CLIP_PLANES_ONLY).
    pub points_clipped_by_center: bool,
    /// `shaderStorageImageExtendedFormats` ligado (imagens de armazenamento R16F, ex. o campo de extinção).
    pub storage_image_ext_formats: bool,
}

impl Gpu {
    pub fn new(
        validation: bool,
        instance_extensions: &[CString],
        create_surface: impl FnOnce(&ash::Entry, &ash::Instance) -> Result<vk::SurfaceKHR>,
    ) -> Result<Self> {
        unsafe {
            let entry = load_entry()?;
            let app_name = c"spaceviewer";
            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .engine_name(app_name)
                .api_version(vk::API_VERSION_1_3);

            let validation_layer = c"VK_LAYER_KHRONOS_validation";
            let mut validation_active = false;
            if validation {
                let layers = entry.enumerate_instance_layer_properties()?;
                validation_active = layers.iter().any(|l| l.layer_name_as_c_str().ok() == Some(validation_layer));
                if !validation_active {
                    log::warn!("validation pedida, mas VK_LAYER_KHRONOS_validation não está instalada");
                }
            }
            let mut ext_ptrs: Vec<*const i8> = instance_extensions.iter().map(|e| e.as_ptr()).collect();
            // Implementações "portability" (MoltenVK no macOS) só são listadas pelo loader com
            // VK_KHR_portability_enumeration + ENUMERATE_PORTABILITY_KHR. A SDL3 já pede a extensão no
            // macOS; ligamos sempre que o loader a oferece (sem duplicar).
            let portability_enum = ash::khr::portability_enumeration::NAME;
            let has_portability_enum = entry
                .enumerate_instance_extension_properties(None)?
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(portability_enum));
            if has_portability_enum && !instance_extensions.iter().any(|e| e.as_c_str() == portability_enum) {
                ext_ptrs.push(portability_enum.as_ptr());
            }
            let mut layer_ptrs: Vec<*const i8> = Vec::new();
            if validation_active {
                layer_ptrs.push(validation_layer.as_ptr());
                ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let mut messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            // Validação de sincronização além da validação padrão.
            let enabled_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
            let mut validation_features =
                vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_features);
            let mut instance_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&ext_ptrs)
                .enabled_layer_names(&layer_ptrs);
            if has_portability_enum {
                instance_info = instance_info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
            }
            if validation_active {
                instance_info = instance_info.push_next(&mut messenger_info).push_next(&mut validation_features);
            }
            let instance = entry.create_instance(&instance_info, None).context("vkCreateInstance")?;

            let debug = if validation_active {
                let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(messenger_info.message_severity)
                    .message_type(messenger_info.message_type)
                    .pfn_user_callback(Some(debug_callback));
                let m = loader.create_debug_utils_messenger(&info, None)?;
                Some((loader, m))
            } else {
                None
            };

            let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
            let surface = create_surface(&entry, &instance).context("criação da surface")?;

            // Escolha do dispositivo: GPU discreta primeiro.
            let mut best: Option<(i32, vk::PhysicalDevice, u32)> = None;
            for pdev in instance.enumerate_physical_devices()? {
                let props = instance.get_physical_device_properties(pdev);
                if props.api_version < vk::API_VERSION_1_3 {
                    continue;
                }
                let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f13);
                instance.get_physical_device_features2(pdev, &mut f2);
                let f = f2.features;
                if f.multi_draw_indirect == 0
                    || f.large_points == 0
                    || f.fragment_stores_and_atomics == 0
                    || f11.shader_draw_parameters == 0
                    || f13.dynamic_rendering == 0
                    || f13.synchronization2 == 0
                    || f13.shader_demote_to_helper_invocation == 0
                {
                    continue;
                }
                let families = instance.get_physical_device_queue_family_properties(pdev);
                let family = families.iter().enumerate().find_map(|(i, q)| {
                    let present =
                        surface_loader.get_physical_device_surface_support(pdev, i as u32, surface).unwrap_or(false);
                    (q.queue_flags.contains(vk::QueueFlags::GRAPHICS) && present && q.timestamp_valid_bits > 0)
                        .then_some(i as u32)
                });
                let Some(family) = family else { continue };
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                    _ => 0,
                };
                if best.is_none_or(|(s, _, _)| score > s) {
                    best = Some((score, pdev, family));
                }
            }
            let (_, pdev, queue_family) = best.ok_or_else(|| {
                anyhow!("nenhuma GPU com Vulkan 1.3 + multiDrawIndirect + largePoints + shaderDrawParameters")
            })?;
            let mut clip = vk::PhysicalDevicePointClippingProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut clip);
            instance.get_physical_device_properties2(pdev, &mut props2);
            let props = props2.properties;
            let points_clipped_by_center = clip.point_clipping_behavior == vk::PointClippingBehavior::ALL_CLIP_PLANES;
            let device_name = props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            log::info!(
                "GPU: {device_name} (Vulkan {}.{}.{})",
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version)
            );

            let mut fq = vk::PhysicalDeviceFeatures2::default();
            instance.get_physical_device_features2(pdev, &mut fq);
            let storage_image_ext_formats = fq.features.shader_storage_image_extended_formats != 0;
            let features = vk::PhysicalDeviceFeatures::default()
                .multi_draw_indirect(true)
                .large_points(true)
                .fragment_stores_and_atomics(true)
                .shader_storage_image_extended_formats(storage_image_ext_formats);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
            // shaderDemoteToHelperInvocation: `discard` em SPIR-V 1.6 (Vulkan 1.3) é OpDemoteToHelperInvocation.
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true)
                .shader_demote_to_helper_invocation(true);
            let priorities = [1.0f32];
            let queue_infos =
                [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&priorities)];
            // VK_KHR_portability_subset (MoltenVK): obrigatória quando o dispositivo a anuncia.
            let mut dev_exts = vec![ash::khr::swapchain::NAME.as_ptr()];
            let portability_subset = ash::khr::portability_subset::NAME;
            if instance
                .enumerate_device_extension_properties(pdev)?
                .iter()
                .any(|e| e.extension_name_as_c_str().ok() == Some(portability_subset))
            {
                log::info!("dispositivo portability (VK_KHR_portability_subset)");
                dev_exts.push(portability_subset.as_ptr());
            }
            let device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_infos)
                .enabled_extension_names(&dev_exts)
                .enabled_features(&features)
                .push_next(&mut f11)
                .push_next(&mut f13);
            let device = instance.create_device(pdev, &device_info, None).context("vkCreateDevice")?;
            let queue = device.get_device_queue(queue_family, 0);
            let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
            let mem_props = instance.get_physical_device_memory_properties(pdev);

            Ok(Gpu {
                entry,
                instance,
                debug,
                surface_loader,
                surface,
                pdev,
                device,
                swapchain_loader,
                queue,
                queue_family,
                mem_props,
                limits: props.limits,
                device_name,
                validation_active,
                points_clipped_by_center,
                storage_image_ext_formats,
            })
        }
    }

    fn pick_memory_type(
        &self,
        type_bits: u32,
        size: u64,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let mut best: Option<(i32, u32)> = None;
        for i in 0..self.mem_props.memory_type_count {
            let ty = self.mem_props.memory_types[i as usize];
            if type_bits & (1 << i) == 0 || !ty.property_flags.contains(required) {
                continue;
            }
            // Não escolhe heaps pequenos demais (ex.: a janela de 256 MB sem ReBAR).
            let heap = self.mem_props.memory_heaps[ty.heap_index as usize];
            if heap.size < size.saturating_mul(4) {
                continue;
            }
            let mut score = 0;
            if ty.property_flags.contains(preferred) {
                score += 2;
            }
            if !ty.property_flags.intersects(avoid) {
                score += 1;
            }
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((score, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// Flags do tipo de memória que `kind` recebe (para log/diagnóstico).
    pub fn memory_flags_for(&self, kind: MemKind) -> vk::MemoryPropertyFlags {
        self.memory_type_for(u32::MAX, 1 << 20, kind)
            .map(|i| self.mem_props.memory_types[i as usize].property_flags)
            .unwrap_or_default()
    }

    pub(crate) fn memory_type_for(&self, type_bits: u32, size: u64, kind: MemKind) -> Result<u32> {
        use vk::MemoryPropertyFlags as F;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        let r = match kind {
            MemKind::Device => self.pick_memory_type(type_bits, size, F::DEVICE_LOCAL, F::DEVICE_LOCAL, F::HOST_VISIBLE),
            MemKind::Dynamic => self.pick_memory_type(type_bits, size, host, F::DEVICE_LOCAL, F::empty()),
            MemKind::Staging => self.pick_memory_type(type_bits, size, host, F::empty(), F::DEVICE_LOCAL),
            MemKind::Readback => self.pick_memory_type(type_bits, size, host, F::HOST_CACHED, F::DEVICE_LOCAL),
        };
        r.or_else(|| {
            // Sem o filtro de tamanho de heap.
            let req = if kind == MemKind::Device { F::DEVICE_LOCAL } else { host };
            self.pick_memory_type(type_bits, 0, req, F::empty(), F::empty())
        })
        .ok_or_else(|| anyhow!("nenhum tipo de memória compatível para {kind:?}"))
    }

    pub fn create_buffer(&self, size: u64, usage: vk::BufferUsageFlags, kind: MemKind) -> Result<Buffer> {
        unsafe {
            let size = size.max(16);
            let info = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self.device.create_buffer(&info, None)?;
            let req = self.device.get_buffer_memory_requirements(buffer);
            let ty = self.memory_type_for(req.memory_type_bits, req.size, kind)?;
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            let memory = match self.device.allocate_memory(&alloc, None) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buffer, None);
                    bail!("vkAllocateMemory de {} MB ({kind:?}) falhou: {e}", req.size >> 20);
                }
            };
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = if kind == MemKind::Device {
                std::ptr::null_mut()
            } else {
                self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8
            };
            Ok(Buffer { buffer, memory, size, ptr })
        }
    }

    pub fn destroy_buffer(&self, b: &mut Buffer) {
        unsafe {
            if b.buffer != vk::Buffer::null() {
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            }
        }
        *b = Buffer::null();
    }

    pub fn create_image_2d(&self, format: vk::Format, extent: vk::Extent2D, usage: vk::ImageUsageFlags) -> Result<Image> {
        unsafe {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = self.device.create_image(&info, None)?;
            let req = self.device.get_image_memory_requirements(image);
            let ty = self.memory_type_for(req.memory_type_bits, req.size, MemKind::Device)?;
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            let memory = self.device.allocate_memory(&alloc, None)?;
            self.device.bind_image_memory(image, memory, 0)?;
            let view = self.create_view(image, format)?;
            Ok(Image { image, memory, view, bytes: req.size })
        }
    }

    pub fn create_view(&self, image: vk::Image, format: vk::Format) -> Result<vk::ImageView> {
        unsafe {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(COLOR_RANGE);
            Ok(self.device.create_image_view(&info, None)?)
        }
    }

    pub fn destroy_image(&self, img: &mut Image) {
        unsafe {
            if img.image != vk::Image::null() {
                self.device.destroy_image_view(img.view, None);
                self.device.destroy_image(img.image, None);
                self.device.free_memory(img.memory, None);
            }
        }
        img.image = vk::Image::null();
        img.bytes = 0;
    }

    pub fn create_shader(&self, spirv: &[u8]) -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spirv))?;
        unsafe { Ok(self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?) }
    }

    /// Pipeline gráfico sem depth, um alvo de cor, viewport/scissor dinâmicos, dynamic rendering.
    #[allow(clippy::too_many_arguments)]
    pub fn create_pipeline(
        &self,
        layout: vk::PipelineLayout,
        vs: &[u8],
        fs: &[u8],
        bindings: &[vk::VertexInputBindingDescription],
        attributes: &[vk::VertexInputAttributeDescription],
        topology: vk::PrimitiveTopology,
        blend: Option<(vk::BlendFactor, vk::BlendFactor)>,
        write_mask: vk::ColorComponentFlags,
        color_format: vk::Format,
    ) -> Result<vk::Pipeline> {
        unsafe {
            let vsm = self.create_shader(vs)?;
            let fsm = self.create_shader(fs)?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vsm).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fsm).name(c"main"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(bindings)
                .vertex_attribute_descriptions(attributes);
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample =
                vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let mut att = vk::PipelineColorBlendAttachmentState::default().color_write_mask(write_mask);
            if let Some((src, dst)) = blend {
                att = att
                    .blend_enable(true)
                    .src_color_blend_factor(src)
                    .dst_color_blend_factor(dst)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(src)
                    .dst_alpha_blend_factor(dst)
                    .alpha_blend_op(vk::BlendOp::ADD);
            }
            let atts = [att];
            let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
            let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let formats = [color_format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&color_blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .push_next(&mut rendering);
            let res = self.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            self.device.destroy_shader_module(vsm, None);
            self.device.destroy_shader_module(fsm, None);
            match res {
                Ok(p) => Ok(p[0]),
                Err((_, e)) => bail!("vkCreateGraphicsPipelines: {e}"),
            }
        }
    }

    /// Pipeline de compute (entrada `main`).
    pub fn create_compute_pipeline(&self, layout: vk::PipelineLayout, cs: &[u8]) -> Result<vk::Pipeline> {
        unsafe {
            let m = self.create_shader(cs)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main");
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let res = self.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            self.device.destroy_shader_module(m, None);
            match res {
                Ok(p) => Ok(p[0]),
                Err((_, e)) => bail!("vkCreateComputePipelines: {e}"),
            }
        }
    }

    /// Grava `f` num command buffer avulso, submete e espera terminar (operações raras: inicializar
    /// imagens, uploads de tabelas, sondas de depuração).
    pub fn one_shot(&self, pool: vk::CommandPool, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        unsafe {
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            self.device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            f(cmd);
            self.device.end_command_buffer(cmd)?;
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmds)];
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let r = self.device.queue_submit2(self.queue, &submit, fence);
            if r.is_ok() {
                self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            }
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(pool, &[cmd]);
            r?;
            Ok(())
        }
    }

    /// Destrói dispositivo, surface e instância. Todos os outros objetos já devem ter sido destruídos.
    pub unsafe fn destroy(&mut self) {
        self.device.destroy_device(None);
        self.surface_loader.destroy_surface(self.surface, None);
        if let Some((loader, m)) = self.debug.take() {
            loader.destroy_debug_utils_messenger(m, None);
        }
        self.instance.destroy_instance(None);
    }
}

pub const COLOR_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

pub const COLOR_LAYERS: vk::ImageSubresourceLayers =
    vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };

/// Barreira de layout de imagem (synchronization2).
#[allow(clippy::too_many_arguments)]
pub unsafe fn image_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barriers = [vk::ImageMemoryBarrier2::default()
        .image(image)
        .old_layout(old)
        .new_layout(new)
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(COLOR_RANGE)];
    device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
}

/// IEEE 754 half -> f32.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal
            let shift = man.leading_zeros() - 21;
            let man = (man << shift) & 0x3ff;
            let exp = 1 - shift as i32 + 112;
            (sign << 31) | ((exp as u32) << 23) | (man << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::half_to_f32;
    #[test]
    fn half() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x7bff), 65504.0);
        assert_eq!(half_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(half_to_f32(0x3555), 0.333_251_95);
    }
}
