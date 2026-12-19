//! Exemplo/bancada de testes do sv-render (janela e entrada: SDL3).
//!
//! ```text
//! cargo run -p sv-render --release --example starfield                      # interativo
//! cargo run -p sv-render --release --example starfield -- --selftest        # energia/centróide
//! cargo run -p sv-render --release --example starfield -- --screenshot out.png --frames 8 [--motion-blur] [--ui] [--kernel compact|gaussian]
//! cargo run -p sv-render --release --example starfield -- --showcase out.png [--kernel …] [--trail PX --angle GRAUS] [--zoom 4]
//! cargo run -p sv-render --release --example starfield -- --bench [--res 2560x1440] [--sizes 1,5,20] [--formats 32,16] [--kernels compact,gaussian]
//!                                                                 # SV_BENCH_DUST=1: com poeira
//! cargo run -p sv-render --release --example starfield -- --sky-test all|field,stars,unres,cons
//! cargo run -p sv-render --release --example starfield -- --sky-shots DIR  # SV_SHOTS=prefixos
//! cargo run -p sv-render --release --example starfield -- --fx-shots DIR   # PSF do instrumento (SV_FX_MW, SV_FX_KERNEL)
//! cargo run -p sv-render --release --example starfield -- --sky-bench [--res 2560x1440] [--frames 120]
//! ```
//! Nos modos automáticos a janela fica OCULTA. Kernel padrão: compact (tecla K alterna no modo interativo).

use std::ffi::CString;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use glam::{DVec3, Mat3, Vec3};
use sv_core::{photometry, GpuStar, NearStar};
use sv_render::{egui, Compression, FrameParams, HdrFormat, HdrImage, Instrument, Kernel, Renderer, RendererConfig, StarDraw, StarRange, Tonemap, UiFrame};

// ---------------------------------------------------------------------------------------------
// Janela + renderer
// ---------------------------------------------------------------------------------------------

struct Gfx {
    // Ordem de drop: renderer antes da janela.
    renderer: Renderer,
    window: sdl3::video::Window,
}

fn create_gfx(video: &sdl3::VideoSubsystem, title: &str, w: u32, h: u32, hidden: bool, cfg: RendererConfig) -> Result<Gfx> {
    let mut b = video.window(title, w, h);
    b.vulkan();
    if hidden {
        b.hidden().borderless();
    } else {
        b.resizable().position_centered();
    }
    let window = b.build().map_err(|e| anyhow!("SDL_CreateWindow: {e}"))?;
    let exts: Vec<CString> = window
        .vulkan_instance_extensions()
        .map_err(|e| anyhow!("SDL_Vulkan_GetInstanceExtensions: {e}"))?
        .into_iter()
        .map(|s| CString::new(s).unwrap())
        .collect();
    let (pw, ph) = window.size_in_pixels();
    let cfg = RendererConfig { width: pw, height: ph, ..cfg };
    let renderer = Renderer::new(cfg, &exts, |_entry, instance| {
        // Com a feature `ash` da crate sdl3, VkInstance/VkSurfaceKHR são os tipos do ash 0.38.
        unsafe { window.vulkan_create_surface(instance.handle()) }.map_err(|e| anyhow!("SDL_Vulkan_CreateSurface: {e}"))
    })?;
    Ok(Gfx { renderer, window })
}

/// Quadro padrão dos testes sintéticos: corte em energia V 1e-4 (m_lim coerente), sem poeira e
/// sem luz não resolvida.
fn default_frame(exposure_scale: f32) -> FrameParams {
    let e_cut_v = 1e-4f32;
    FrameParams { exposure_scale, e_cut_v, m_lim: m_lim_for(exposure_scale, e_cut_v), ..FrameParams::default() }
}

/// m_lim que corresponde ao corte `e_cut_v` na exposição dada (inversa de `cut_energy_v`).
fn m_lim_for(exposure_scale: f32, e_cut_v: f32) -> f32 {
    photometry::apparent_mag_from_irradiance(e_cut_v as f64 / exposure_scale as f64) as f32
}

fn parse_kernel(s: &str) -> Result<Kernel> {
    match s {
        "compact" | "c" => Ok(Kernel::Compact),
        "gaussian" | "gauss" | "g" => Ok(Kernel::Gaussian),
        _ => bail!("kernel desconhecido: {s} (use compact ou gaussian)"),
    }
}

// PRNG determinístico (xoshiro256**), sem dependências.
struct Rng([u64; 4]);
impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }
    fn u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    /// Uniforme em [0, 1).
    fn f(&mut self) -> f64 {
        (self.u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
    fn normal(&mut self) -> f64 {
        let u = self.f().max(1e-300);
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.f()).cos()
    }
}

/// Cor da LUT exatamente como o shader interpola.
fn lut_color(lut: &[[f32; 4]; 256], packed: u32) -> [f64; 3] {
    let t = (packed >> 16) as f32 * (255.0 / 65535.0);
    let fi = t.floor().min(254.0);
    let i = fi as usize;
    let w = (t - fi) as f64;
    std::array::from_fn(|c| lut[i][c] as f64 * (1.0 - w) + lut[i + 1][c] as f64 * w)
}

fn lut_max(lut: &[[f32; 4]; 256]) -> f32 {
    lut.iter().map(|c| c[0].max(c[1]).max(c[2])).fold(0.0, f32::max)
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();

    let sdl = sdl3::init().map_err(|e| anyhow!("SDL_Init: {e}"))?;
    let video = sdl.video().map_err(|e| anyhow!("SDL video: {e}"))?;

    let kernel = val("--kernel").map(|s| parse_kernel(&s)).transpose()?.unwrap_or(Kernel::Compact);
    let code = if has("--selftest") {
        selftest::run(&video)?
    } else if let Some(which) = val("--sky-test") {
        skytest::run_tests(&video, &which)?
    } else if let Some(dir) = val("--sky-shots") {
        skytest::shots(&video, PathBuf::from(dir))?
    } else if let Some(dir) = val("--fx-shots") {
        skytest::fx_shots(&video, PathBuf::from(dir))?
    } else if has("--sky-bench") {
        let (w, h) = parse_res(val("--res").as_deref().unwrap_or("2560x1440"))?;
        let frames: u32 = val("--frames").map(|s| s.parse()).transpose()?.unwrap_or(120);
        skytest::bench(&video, w, h, frames)?
    } else if let Some(path) = val("--showcase") {
        let trail: f64 = val("--trail").map(|s| s.parse()).transpose()?.unwrap_or(0.0);
        let angle: f64 = val("--angle").map(|s| s.parse()).transpose()?.unwrap_or(0.0);
        let zoom: u32 = val("--zoom").map(|s| s.parse()).transpose()?.unwrap_or(4);
        let (code, w, h) = scene::showcase(&video, PathBuf::from(&path), kernel, trail, angle)?;
        let v: Vec<u32> = val("--crop").map(|c| c.split(',').map(|s| s.parse().unwrap()).collect()).unwrap_or(vec![0, 0, w, h]);
        crop_png(&PathBuf::from(&path), v[0], v[1], v[2], v[3], zoom)?;
        code
    } else if let Some(path) = val("--screenshot") {
        let frames: u32 = val("--frames").map(|s| s.parse()).transpose()?.unwrap_or(8);
        let (w, h) = parse_res(val("--res").as_deref().unwrap_or("1920x1080"))?;
        let spin: f64 = val("--spin").map(|s| s.parse()).transpose()?.unwrap_or(0.004);
        let code = scene::screenshot(&video, PathBuf::from(&path), frames, has("--motion-blur"), has("--ui"), w, h, val("--m-white").map(|s| s.parse()).transpose()?, spin, kernel)?;
        if let Some(crop) = val("--crop") {
            let v: Vec<u32> = crop.split(',').map(|s| s.parse().unwrap()).collect();
            let zoom: u32 = val("--zoom").map(|s| s.parse()).transpose()?.unwrap_or(4);
            crop_png(&PathBuf::from(&path), v[0], v[1], v[2], v[3], zoom)?;
        }
        code
    } else if has("--bench") {
        let (w, h) = parse_res(val("--res").as_deref().unwrap_or("2560x1440"))?;
        let sizes: Vec<f64> = val("--sizes").unwrap_or("1,5,20".into()).split(',').map(|s| s.parse().unwrap()).collect();
        let formats: Vec<u32> = val("--formats").unwrap_or("32,16".into()).split(',').map(|s| s.parse().unwrap()).collect();
        let frames: u32 = val("--frames").map(|s| s.parse()).transpose()?.unwrap_or(60);
        let kernels: Vec<Kernel> = val("--kernels").unwrap_or("compact,gaussian".into()).split(',').map(parse_kernel).collect::<Result<_>>()?;
        bench::run(&video, w, h, &sizes, &formats, &kernels, frames, has("--validation"))?
    } else {
        // `--hidden --frames N`: roda o laço interativo com a janela oculta por N quadros (teste).
        let mut pump = sdl.event_pump().map_err(|e| anyhow!("event pump: {e}"))?;
        let frames: Option<u64> = val("--frames").map(|s| s.parse()).transpose()?;
        scene::interactive(&video, &mut pump, has("--hidden"), frames, kernel)?
    };
    std::process::exit(code);
}

/// Recorta uma região do PNG e amplia por vizinho mais próximo (para inspecionar pixels).
fn crop_png(path: &std::path::Path, x: u32, y: u32, w: u32, h: u32, zoom: u32) -> Result<()> {
    let mut reader = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?)).read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size().context("png grande demais")?];
    let info = reader.next_frame(&mut buf)?;
    let (iw, ih) = (info.width, info.height);
    let (w, h) = (w.min(iw - x), h.min(ih - y));
    let mut out = vec![0u8; (w * zoom * h * zoom * 3) as usize];
    for oy in 0..h * zoom {
        for ox in 0..w * zoom {
            let s = (((y + oy / zoom) * iw + x + ox / zoom) * 3) as usize;
            let d = ((oy * w * zoom + ox) * 3) as usize;
            out[d..d + 3].copy_from_slice(&buf[s..s + 3]);
        }
    }
    let dst = path.with_file_name(format!("{}_crop.png", path.file_stem().unwrap().to_string_lossy()));
    let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&dst)?), w * zoom, h * zoom);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header()?;
    wr.write_image_data(&out)?;
    wr.finish()?;
    println!("recorte {w}x{h}+{x}+{y} ×{zoom} em {}", dst.display());
    Ok(())
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn parse_res(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s.split_once('x').context("resolução: use LxA, ex. 2560x1440")?;
    Ok((w.parse()?, h.parse()?))
}

fn report_validation(r: &Renderer) -> i32 {
    let (e, w) = r.validation_counts();
    if r.validation_active() {
        println!("validation layers: {e} erro(s), {w} aviso(s)");
        (e + w > 0) as i32
    } else {
        println!("validation layers: INATIVAS");
        0
    }
}

// ---------------------------------------------------------------------------------------------
// --selftest
// ---------------------------------------------------------------------------------------------
mod selftest {
    use super::*;

    const W: u32 = 512;
    const H: u32 = 512;
    const SUM_TOL: f64 = 0.02;
    const CEN_TOL: f64 = 0.05;
    /// Estrela isolada: nenhum pixel pode passar de S·(1 + PEAK_TOL).
    const PEAK_TOL: f64 = 1e-3;
    /// Cores da LUT: solar, muito vermelha, muito azul.
    const TEFFS: [f32; 3] = [5772.0, 2000.0, 40000.0];

    struct Probe {
        sum: [f64; 3],
        cx: [f64; 3],
        cy: [f64; 3],
        /// Maior valor de qualquer canal em qualquer pixel.
        max: f64,
        /// Pixels com algum canal acima do limiar pedido.
        npix: u32,
    }

    impl Probe {
        /// Centróide da luz total (R + G + B).
        fn center(&self) -> (f64, f64) {
            let (mut t, mut x, mut y) = (0.0, 0.0, 0.0);
            for c in 0..3 {
                if self.sum[c] != 0.0 {
                    t += self.sum[c];
                    x += self.cx[c] * self.sum[c];
                    y += self.cy[c] * self.sum[c];
                }
            }
            (x / t, y / t)
        }
    }

    fn probe(img: &HdrImage, thr: f32) -> Probe {
        let (mut s, mut sx, mut sy) = ([0f64; 3], [0f64; 3], [0f64; 3]);
        let mut max = 0f32;
        let mut npix = 0u32;
        let w = img.width as usize;
        for (i, p) in img.data.chunks_exact(4).enumerate() {
            if p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0 {
                continue;
            }
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            for c in 0..3 {
                let v = p[c] as f64;
                s[c] += v;
                sx[c] += v * x;
                sy[c] += v * y;
            }
            let m = p[0].max(p[1]).max(p[2]);
            max = max.max(m);
            npix += (m > thr) as u32;
        }
        Probe { sum: s, cx: std::array::from_fn(|c| sx[c] / s[c]), cy: std::array::from_fn(|c| sy[c] / s[c]), max: max as f64, npix }
    }

    /// Resultado de um caso: erro relativo de soma (pior canal), erro de centróide (pior canal, px),
    /// maior pixel / S, comprimento do rastro (px) e nº de pixels acima de 1% de S.
    #[derive(Clone, Copy, Default)]
    struct Meas {
        /// Soma medida por canal (monotonia da compressão).
        sum: [f64; 3],
        sum_err: f64,
        cen_err: f64,
        peak: f64,
        trail: f64,
        npix: u32,
    }

    #[derive(Default, Clone)]
    struct Row {
        label: String,
        n: u32,
        max_sum: f64,
        mean_sum: f64,
        max_cen: f64,
        max_peak: f64,
        /// Linha de estrela isolada (sem disco): confere pico ≤ S·(1 + PEAK_TOL).
        check_peak: bool,
        worst: String,
        /// Casos em que o draw foi submetido a: pontos, pontos-com-rastro, quads.
        routes: [u32; 3],
    }

    impl Row {
        fn new(label: String, check_peak: bool) -> Row {
            Row { label, check_peak, ..Default::default() }
        }
        fn add(&mut self, m: &Meas, desc: impl FnOnce() -> String) {
            self.n += 1;
            self.mean_sum += m.sum_err.abs();
            let bad = !m.sum_err.is_finite() || !m.cen_err.is_finite() || !m.peak.is_finite();
            let peak_bad = self.check_peak && m.peak > 1.0 + PEAK_TOL && m.peak > self.max_peak;
            if bad || m.sum_err.abs() > self.max_sum || (m.cen_err > self.max_cen && m.cen_err > CEN_TOL) || peak_bad {
                self.worst = format!("{} soma {:+.2}% centro {:.3}px pico {:.4}·S", desc(), m.sum_err * 100.0, m.cen_err, m.peak);
            }
            self.max_sum = if bad { f64::INFINITY } else { self.max_sum.max(m.sum_err.abs()) };
            self.max_cen = if bad { f64::INFINITY } else { self.max_cen.max(m.cen_err) };
            self.max_peak = if bad { f64::INFINITY } else { self.max_peak.max(m.peak) };
        }
        fn route(&mut self, r: [u32; 3]) {
            for i in 0..3 {
                self.routes[i] += r[i];
            }
        }
        fn ok(&self) -> bool {
            self.max_sum <= SUM_TOL && self.max_cen <= CEN_TOL && (!self.check_peak || self.max_peak <= 1.0 + PEAK_TOL)
        }
    }

    struct Ctx<'a> {
        r: &'a mut Renderer,
        lut: [[f32; 4]; 256],
        fp: FrameParams,
        focal: f64,
        rows: Vec<Row>,
        /// Draws submetidos por pipeline no último caso (pontos, pontos-com-rastro, quads).
        last_routes: [u32; 3],
    }

    fn project(view: &Mat3, rel: Vec3, focal: f64) -> (f64, f64) {
        let pc = view.as_dmat3() * rel.as_dvec3();
        let s = focal / -pc.z;
        (W as f64 * 0.5 + pc.x * s, H as f64 * 0.5 - pc.y * s)
    }

    /// Direção (espaço da câmera) que cai no pixel (px, py).
    fn dir_for_pixel(px: f64, py: f64, focal: f64) -> DVec3 {
        DVec3::new((px - W as f64 * 0.5) / focal, -(py - H as f64 * 0.5) / focal, -1.0).normalize()
    }

    #[derive(Clone, Copy)]
    struct ChunkCase {
        px: f64,
        py: f64,
        /// Energia do canal mais forte.
        emax: f64,
        teff: f32,
        dist: f64,
        offset_now: Vec3,
        offset_open: Vec3,
        view_open: Mat3,
        motion_blur: bool,
        force_quads: bool,
        /// Tuning::trail_point_max_px (0 = rastros sempre em quads).
        trail_point_max: f32,
        bright_count: u32,
    }

    /// Desenha uma estrela de chunk isolada e mede a imagem HDR.
    fn chunk_case(c: &mut Ctx, k: &ChunkCase) -> Result<Meas> {
        chunk_case_img(c, k).map(|(m, _)| m)
    }

    /// `chunk_case` devolvendo também a imagem HDR.
    fn chunk_case_img(c: &mut Ctx, k: &ChunkCase) -> Result<(Meas, HdrImage)> {
        let exposure = c.fp.exposure_scale as f64;
        let world = dir_for_pixel(k.px, k.py, c.focal) * k.dist; // view_now = identidade
        let pos = (world - k.offset_now.as_dvec3()).as_vec3();
        let tcode = sv_core::teff_code(k.teff) as u32;
        let col = lut_color(&c.lut, tcode << 16);
        let cmax = col[0].max(col[1]).max(col[2]);
        let lum = k.emax * 4.0 * std::f64::consts::PI * k.dist * k.dist / (exposure * cmax);
        let star = GpuStar::new(pos.to_array(), lum as f32, k.teff);
        // Esperado, a partir do que a GPU de fato recebe (códigos quantizados, posição f32).
        let rel_now = Vec3::from_array(star.pos) + k.offset_now;
        let rel_open = Vec3::from_array(star.pos) + k.offset_open;
        let d2 = rel_now.as_dvec3().length_squared();
        let e = star.lum_v() as f64 * exposure / (4.0 * std::f64::consts::PI * d2);
        let expect: [f64; 3] = std::array::from_fn(|i| e * lut_color(&c.lut, star.packed)[i]);
        let (cf_lo, cf_hi) = compress_band(&c.fp, expect[0].max(expect[1]).max(expect[2]));
        let (nx, ny) = project(&Mat3::IDENTITY, rel_now, c.focal);
        let (ox, oy) = if k.motion_blur { project(&k.view_open, rel_open, c.focal) } else { (nx, ny) };
        let (ex, ey) = (0.5 * (nx + ox), 0.5 * (ny + oy));
        let trail = ((nx - ox).powi(2) + (ny - oy).powi(2)).sqrt();

        let mut fp = c.fp;
        fp.motion_blur = k.motion_blur;
        fp.view_open = k.view_open;
        let mut tun = c.r.tuning();
        tun.force_quads = k.force_quads;
        tun.trail_point_max_px = k.trail_point_max;
        c.r.set_tuning(tun);
        let range = c.r.alloc_stars(&[star])?;
        let draw = StarDraw {
            first: range.first,
            count: 1,
            bright_count: k.bright_count,
            min_dist: (d2.sqrt() * 0.999) as f32,
            offset_now: k.offset_now,
            offset_open: k.offset_open,
            near_radius: 0.0,
        };
        c.r.request_hdr_readback();
        c.r.render(&fp, &[draw], &[], Vec3::ZERO, None)?;
        let st = c.r.stats();
        c.last_routes = [st.point_draws, st.trail_point_draws, st.quad_draws + st.bright_draws];
        c.r.free_stars(range);
        let img = c.r.take_hdr_readback().context("sem readback HDR")?;
        let s = fp.saturation_level as f64;
        let p = probe(&img, (0.01 * s) as f32);
        // Cada canal é conferido separadamente (energia e centróide).
        let emax = expect[0].max(expect[1]).max(expect[2]);
        let mut m = Meas { peak: p.max / s, trail, npix: p.npix, sum: p.sum, ..Default::default() };
        for i in 0..3 {
            if expect[i] <= 0.0 {
                continue;
            }
            let se = band_err(p.sum[i] / expect[i], cf_lo, cf_hi);
            if se.abs() > m.sum_err.abs() || se.is_nan() {
                m.sum_err = se;
            }
            if expect[i] >= 1e-3 * emax {
                let ce = ((p.cx[i] - ex).powi(2) + (p.cy[i] - ey).powi(2)).sqrt();
                m.cen_err = if ce.is_nan() { f64::INFINITY } else { m.cen_err.max(ce) };
            }
        }
        Ok((m, img))
    }

    const SUBPIX: [(f64, f64); 9] =
        [(0.0, 0.0), (0.5, 0.5), (0.25, 0.75), (0.13, 0.41), (0.77, 0.06), (0.5, 0.0), (0.999, 0.501), (0.33, 0.33), (0.62, 0.91)];

    fn rot_for_trail(dir_px: f64, len_px: f64, at: DVec3, focal: f64) -> Mat3 {
        // Rotação pequena em torno de um eixo perpendicular à direção da estrela, que a desloca
        // ~len_px na direção de tela `dir_px` (radianos, x para a direita, y para baixo).
        let screen = DVec3::new(dir_px.cos(), -dir_px.sin(), 0.0);
        let axis = at.cross(screen).normalize();
        let angle = len_px / focal * at.z.abs().powi(2); // px/rad ≈ F / cos²θ
        Mat3::from_axis_angle(axis.as_vec3(), angle as f32)
    }

    fn kernel_name(k: Kernel) -> &'static str {
        match k {
            Kernel::Compact => "C",
            Kernel::Gaussian => "G",
        }
    }

    /// Cor da LUT para uma NearStar (o shader usa log2(teff/1000)/6).
    fn near_color(lut: &[[f32; 4]; 256], teff: f32) -> [f64; 3] {
        let t = ((teff / 1000.0).log2() / 6.0).clamp(0.0, 1.0) * 255.0;
        let fi = t.floor().min(254.0);
        std::array::from_fn(|i| lut[fi as usize][i] as f64 * (1.0 - (t - fi) as f64) + lut[fi as usize + 1][i] as f64 * (t - fi) as f64)
    }

    /// Desenha uma NearStar isolada e mede (centróide da luz total).
    #[allow(clippy::too_many_arguments)]
    fn near_case(c: &mut Ctx, px: f64, py: f64, r_px: f64, etot: f64, teff: f32, trail_px: f64, motion_blur: bool) -> Result<Meas> {
        let exposure = c.fp.exposure_scale as f64;
        let d = 1e-3f64;
        let pos = (dir_for_pixel(px, py, c.focal) * d).as_vec3();
        let radius = d * r_px / (c.focal * c.focal + r_px * r_px).sqrt();
        let col = near_color(&c.lut, teff);
        let cmax = col[0].max(col[1]).max(col[2]);
        let d2 = pos.as_dvec3().length_squared();
        let lum = (etot * 4.0 * std::f64::consts::PI * d2 / (exposure * cmax)) as f32;
        let star = NearStar { pos: pos.to_array(), lum_v: lum, radius_pc: radius as f32, teff, _pad: [0.0; 2] };
        let off_open = Vec3::new(0.6, 0.8, 0.0) * (trail_px * d / c.focal) as f32;
        let e = lum as f64 * exposure / (4.0 * std::f64::consts::PI * d2);
        let (nx, ny) = project(&Mat3::IDENTITY, pos, c.focal);
        let (ox, oy) = if motion_blur { project(&Mat3::IDENTITY, pos + off_open, c.focal) } else { (nx, ny) };
        let mut fp = c.fp;
        fp.motion_blur = motion_blur;
        c.r.request_hdr_readback();
        c.r.render(&fp, &[], &[star], off_open, None)?;
        let img = c.r.take_hdr_readback().context("sem readback HDR")?;
        let s = fp.saturation_level as f64;
        let p = probe(&img, (0.01 * s) as f32);
        let mut m = Meas { peak: p.max / s, trail: trail_px, npix: p.npix, sum: p.sum, ..Default::default() };
        let (cf_lo, cf_hi) = compress_band(&c.fp, e * col[0].max(col[1]).max(col[2]));
        for i in 0..3 {
            let x = band_err(p.sum[i] / (e * col[i]), cf_lo, cf_hi);
            if x.abs() > m.sum_err.abs() || x.is_nan() {
                m.sum_err = x;
            }
        }
        let (cx, cy) = p.center();
        let ce = ((cx - 0.5 * (nx + ox)).powi(2) + (cy - 0.5 * (ny + oy)).powi(2)).sqrt();
        m.cen_err = if ce.is_nan() { f64::INFINITY } else { ce };
        Ok(m)
    }

    /// Todos os grupos de casos para o kernel de `c.fp.kernel`.
    fn run_kernel(c: &mut Ctx, base: ChunkCase) -> Result<()> {
        let focal = c.focal;
        let kn = kernel_name(c.fp.kernel);
        let thr = c.r.bright_energy_threshold(&c.fp) as f64 * lut_max(&c.lut) as f64 / 0.98;

        // 1/2. Sem rastro: rota automática (pontos; quads acima do limiar) e tudo forçado em quads.
        //      Cada energia em 9 posições sub-pixel × 3 cores (solar, muito vermelha, muito azul).
        let energies = [
            1.05e-4, 2e-4, 4.9e-4, 5.1e-4, 7e-4, 1e-3, 1.3e-3, 1.6e-3, 2e-3, 3e-3, 1e-2, 0.1, 0.9, 1.0, 1.1, 1.5, 2.0, 2.7, 2.9, 3.3, 4.0, 5.0, 6.0,
            7.5, 9.0, 12.0, 16.0, 25.0, 60.0, 250.0, 700.0, 800.0, 1000.0, 3000.0, 10000.0,
        ];
        for (force, name) in [(false, "sem rastro, rota auto"), (true, "sem rastro, quads")] {
            for &emax in &energies {
                let route = if force {
                    "quad"
                } else if emax > thr {
                    "quad*"
                } else {
                    "ponto"
                };
                let mut row = Row::new(format!("{kn} {name:<21} E={emax:<8.3e} [{route}]"), true);
                for (i, &(sx, sy)) in SUBPIX.iter().enumerate() {
                    for &teff in &TEFFS {
                        let k = ChunkCase { px: 250.0 + 3.0 * i as f64 + sx, py: 262.0 - 2.0 * i as f64 + sy, emax, teff, force_quads: force, ..base };
                        let m = chunk_case(c, &k)?;
                        row.route(c.last_routes);
                        row.add(&m, || format!("sub=({sx},{sy}) T={teff}:"));
                    }
                }
                c.rows.push(row);
            }
        }

        // 2b. Outro nível de saturação (S = 0.25): as mesmas fórmulas com E/S.
        {
            let saved = c.fp;
            c.fp.saturation_level = 0.25;
            let mut row = Row::new(format!("{kn} sem rastro, S = 0.25, E/S = 0.5 … 4000"), true);
            for &es in &[0.5, 1.2, 2.25, 6.0, 20.0, 300.0, 4000.0] {
                for &(sx, sy) in &SUBPIX[..5] {
                    for &teff in &TEFFS {
                        let k = ChunkCase { px: 255.0 + sx, py: 257.0 + sy, emax: es * 0.25, teff, ..base };
                        let m = chunk_case(c, &k)?;
                        row.route(c.last_routes);
                        row.add(&m, || format!("E/S={es} sub=({sx},{sy}) T={teff}:"));
                    }
                }
            }
            c.rows.push(row);
            c.fp = saved;
        }

        // 3. Rastros por rotação da câmera (view_open ≠ view_now).
        let trail_energies = [1.2e-4, 4e-4, 6e-4, 9e-4, 1.5e-3, 2.1e-3, 3e-3, 0.03, 0.9, 1.6, 2.5, 4.0, 6.0, 12.0, 25.0, 40.0, 150.0, 2000.0, 10000.0];
        for (tpm, route) in [(24.0f32, "pontos"), (0.0, "quads")] {
            for &len in &[0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.4, 2.5, 7.3, 11.0, 25.0, 80.0] {
                let mut row = Row::new(format!("{kn} rastro (rotação) L≈{len:<5} px [{route}]"), true);
                for &ang_deg in &[0.0f64, 17.0, 44.0, 45.0, 90.0, 133.0] {
                    for (ei, &emax) in trail_energies.iter().enumerate() {
                        for (si, &(sx, sy)) in SUBPIX[..4].iter().enumerate() {
                            let (px, py) = (256.0 + sx, 256.0 + sy);
                            let at = dir_for_pixel(px, py, focal);
                            let view_open = rot_for_trail(ang_deg.to_radians(), len, at, focal);
                            let teff = TEFFS[(ei + si) % 3];
                            let k = ChunkCase { px, py, emax, teff, view_open, motion_blur: true, trail_point_max: tpm, ..base };
                            let m = chunk_case(c, &k)?;
                            row.route(c.last_routes);
                            row.add(&m, || format!("E={emax:e} T={teff} ang={ang_deg}° L={:.2} sub=({sx},{sy}):", m.trail));
                        }
                    }
                }
                c.rows.push(row);
            }
        }

        // 4. Rastros por translação (offset_open ≠ offset_now), fora do centro da tela.
        for (tpm, route) in [(24.0f32, "pontos"), (0.0, "quads")] {
            for &len in &[0.3, 0.9, 4.0, 31.0] {
                let mut row = Row::new(format!("{kn} rastro (translação) L≈{len:<5} px [{route}]"), true);
                for &ang_deg in &[0.0f64, 28.0, 90.0, 200.0] {
                    for (ei, &emax) in [1.2e-4, 7e-4, 2.5e-3, 0.5, 3.0, 20.0, 300.0].iter().enumerate() {
                        for &(sx, sy) in &SUBPIX[..3] {
                            let a = ang_deg.to_radians();
                            // Câmera andou: na abertura a estrela estava deslocada de −L na tela.
                            let shift = Vec3::new(a.cos() as f32, -(a.sin() as f32), 0.0) * (len * base.dist / focal) as f32;
                            let teff = TEFFS[ei % 3];
                            let k = ChunkCase {
                                px: 180.0 + sx,
                                py: 300.0 + sy,
                                emax,
                                teff,
                                offset_open: base.offset_now - shift,
                                motion_blur: true,
                                trail_point_max: tpm,
                                ..base
                            };
                            let m = chunk_case(c, &k)?;
                            row.route(c.last_routes);
                            row.add(&m, || format!("E={emax:e} T={teff} ang={ang_deg}° L={:.2} sub=({sx},{sy}):", m.trail));
                        }
                    }
                }
                c.rows.push(row);
            }
        }

        // 4b. Sem prefixo brilhante (bright_count = 0): nada vai para os quads, então quem desenha
        //     é o pipeline de pontos — inclusive estrelas grandes (ponto de até 2047 px), o que
        //     cobre o caso de um bright_count subestimado pelo app.
        for (mb, name) in [(false, "só pontos (bright_count=0), sem rastro"), (true, "só pontos-rastro (bright_count=0), L≈3")] {
            let mut row = Row::new(format!("{kn} {name}"), true);
            for &emax in &[1.2e-4, 1.5e-3, 0.5, 30.0, 100.0, 1000.0, 10000.0] {
                for &(sx, sy) in &SUBPIX[..4] {
                    let (px, py) = (256.0 + sx, 256.0 + sy);
                    let view_open = if mb { rot_for_trail(0.5, 3.0, dir_for_pixel(px, py, focal), focal) } else { Mat3::IDENTITY };
                    let k = ChunkCase { px, py, emax, view_open, motion_blur: mb, trail_point_max: 24.0, bright_count: 0, ..base };
                    let m = chunk_case(c, &k)?;
                    row.route(c.last_routes);
                    row.add(&m, || format!("E={emax:e} sub=({sx},{sy}):"));
                }
            }
            if row.routes[2] != 0 || row.routes[if mb { 1 } else { 0 }] != row.n {
                bail!("rota inesperada em '{name}': {:?}", row.routes);
            }
            c.rows.push(row);
        }

        // 5. Estrelas near. Primeiro só a parte PSF (disco sub-pixel): é o kernel do modo ativo.
        let mut tun = c.r.tuning();
        tun.force_quads = false;
        tun.trail_point_max_px = 12.0;
        c.r.set_tuning(tun);
        {
            let mut row = Row::new(format!("{kn} near: só PSF (r=0.2 px), E = 0.02 … 1e4"), true);
            for &etot in &[0.02, 0.9, 3.0, 6.0, 16.0, 500.0, 1e4] {
                for &(sx, sy) in &SUBPIX {
                    for &teff in &[5772.0f32, 3000.0, 30000.0] {
                        let m = near_case(c, 256.0 + sx, 256.0 + sy, 0.2, etot, teff, 0.0, false)?;
                        row.add(&m, || format!("E={etot:e} sub=({sx},{sy}) T={teff}:"));
                    }
                }
            }
            c.rows.push(row);
            let mut row = Row::new(format!("{kn} near: só PSF com rastro (translação)"), true);
            for &len in &[0.8, 5.0, 40.0] {
                for &etot in &[0.05, 2.0, 30.0, 800.0] {
                    for &(sx, sy) in &SUBPIX[..4] {
                        let m = near_case(c, 256.0 + sx, 256.0 + sy, 0.1, etot, 5772.0, len, true)?;
                        row.add(&m, || format!("E={etot:e} L={len} sub=({sx},{sy}):"));
                    }
                }
            }
            c.rows.push(row);
        }
        // Disco + PSF.
        for &r_px in &[0.55, 0.8, 1.0, 1.2, 1.45, 1.6, 2.5, 6.0, 20.0, 70.0, 200.0] {
            let mut row = Row::new(format!("{kn} near: disco r={r_px:<5} px"), false);
            for &etot in &[0.02, 3.0, 500.0, 1e5, 1e9] {
                // Com disco pequeno a PSF leva parte da energia: limita para caber no alvo.
                if etot > 1e3 && r_px < 1.5 {
                    continue;
                }
                for &(sx, sy) in &SUBPIX {
                    for &teff in &[5772.0f32, 3600.0] {
                        let m = near_case(c, 256.0 + sx, 256.0 + sy, r_px, etot, teff, 0.0, false)?;
                        row.add(&m, || format!("E={etot:e} sub=({sx},{sy}) T={teff}:"));
                    }
                }
            }
            c.rows.push(row);
        }
        {
            let mut row = Row::new(format!("{kn} near: disco + PSF com rastro (translação)"), false);
            for &len in &[0.8, 5.0, 40.0] {
                for &r_px in &[1.1, 8.0] {
                    for &etot in &[0.05, 30.0] {
                        for &(sx, sy) in &SUBPIX[..4] {
                            let m = near_case(c, 256.0 + sx, 256.0 + sy, r_px, etot, 5772.0, len, true)?;
                            row.add(&m, || format!("E={etot:e} r={r_px} L={len} sub=({sx},{sy}):"));
                        }
                    }
                }
            }
            c.rows.push(row);
        }

        // 7. Campo: muitas estrelas em vários chunks, com upload acima do orçamento do quadro
        //    (fila de pendentes), near_radius por draw e liberação/realocação de ranges.
        let field_row = field_test(c)?;
        c.rows.push(field_row);
        Ok(())
    }

    /// Faixa [lo, hi] da razão energia desenhada / física (por canal) com a compressão
    /// (FrameParams::compression), pelo canal mais forte E e joelho K: núcleo C1 = K(1 + ln(E/K)),
    /// efeitos C2 = K(1 + ln(E/K)/2)² (fx.glsl). Compacto (tudo é núcleo): exatamente C1/E.
    /// Telescópio (a PSF inteira é escalada por C2): exatamente C2/E. Olho: a soma é
    /// C1(E(1 − φ)) + φ·C2(E), φ = fração dos efeitos, que fica entre C1(E) (C1 côncava, C2 ≥ C1)
    /// e E. Modo fiel: exatamente 1.
    fn compress_band(fp: &FrameParams, emax: f64) -> (f64, f64) {
        let k = fp.compression_knee as f64 * fp.saturation_level as f64;
        if fp.compression == Compression::Compressed && emax > k {
            let l = (emax / k).ln();
            let c1 = k * (1.0 + l) / emax;
            let c2 = k * (1.0 + 0.5 * l).powi(2) / emax;
            match fp.instrument {
                Instrument::Compact => (c1, c1),
                Instrument::Telescope => (c2, c2),
                Instrument::Eye => (c1, 1.0),
            }
        } else {
            (1.0, 1.0)
        }
    }

    /// Ângulo (graus, mod 90, anti-horário na tela com y para cima) dos picos de difração de uma
    /// estrela centrada em (cx, cy), no anel r0 ≤ ρ < r1: média circular de 4θ ponderada pelo
    /// excesso do canal G sobre a mediana de cada anel de 1 px (o halo e os anéis, simétricos, saem).
    fn spike_angle(img: &HdrImage, cx: f64, cy: f64, r0: f64, r1: f64) -> f64 {
        let w = img.width as usize;
        let mut rings: Vec<Vec<(f64, f64)>> = vec![Vec::new(); (r1 - r0).ceil() as usize];
        for (i, p) in img.data.chunks_exact(4).enumerate() {
            let (dx, dy) = ((i % w) as f64 + 0.5 - cx, -((i / w) as f64 + 0.5 - cy));
            let rho = (dx * dx + dy * dy).sqrt();
            if rho >= r0 && rho < r1 {
                rings[(rho - r0) as usize].push((dy.atan2(dx), p[1] as f64));
            }
        }
        let (mut sc, mut ss) = (0.0, 0.0);
        for ring in &mut rings {
            if ring.is_empty() {
                continue;
            }
            let mut v: Vec<f64> = ring.iter().map(|x| x.1).collect();
            v.sort_by(|a, b| a.total_cmp(b));
            let med = v[v.len() / 2];
            for &(th, g) in ring.iter() {
                let wt = (g - med).max(0.0);
                sc += wt * (4.0 * th).cos();
                ss += wt * (4.0 * th).sin();
            }
        }
        (ss.atan2(sc).to_degrees() / 4.0).rem_euclid(90.0)
    }

    /// Diferença angular mod 90 (graus, em [0, 45]).
    fn angle_diff90(a: f64, b: f64) -> f64 {
        let d = (a - b).rem_euclid(90.0);
        d.min(90.0 - d)
    }

    /// Telescópio: normalização da PSF (CPU) e ângulo dos picos (45° = "X", 20°, 0° = "+") medido na
    /// imagem, dentro da textura (ρ < R_t) e na linha analítica de fora.
    fn run_psf_checks(c: &mut Ctx, base: ChunkCase) -> Result<()> {
        let saved_fp = c.fp;
        let saved_t = c.r.tuning();
        let (norm, ld, rt) = c.r.psf_info();
        println!("PSF do telescópio: λ/D = {ld:.3} px, R_t = {rt:.0} px, normalização RGB = {norm:.4?}");
        let mut row = Row::new("telescópio: normalização da PSF (∫ = 1 por canal)".into(), false);
        for &n in &norm {
            row.add(&Meas { sum_err: n as f64 - 1.0, ..Default::default() }, || "normalização:".into());
        }
        c.rows.push(row);
        // Erro de ângulo vai no campo de centróide (graus em vez de px), tolerância 1.5°.
        let mut row = Row::new("telescópio: ângulo dos picos (centro = erro°/30)".into(), false);
        let mut t = saved_t;
        t.fx_max_px = 250.0;
        t.force_quads = false;
        c.fp = FrameParams { instrument: Instrument::Telescope, compression: Compression::Faithful, ..saved_fp };
        for &ang in &[45.0f32, 20.0, 0.0] {
            t.psf_spike_angle_deg = ang;
            c.r.set_tuning(t);
            let k = ChunkCase { px: 256.3, py: 255.6, emax: 1e5 * saved_fp.saturation_level as f64, teff: 5772.0, ..base };
            let (_, img) = chunk_case_img(c, &k)?;
            for (r0, r1) in [(12.0, 60.0), (rt as f64 + 6.0, 240.0)] {
                let got = spike_angle(&img, k.px, k.py, r0, r1);
                let err = angle_diff90(got, ang as f64);
                println!("  picos a {ang}°: medido {got:.2}° no anel {r0:.0}–{r1:.0} px (erro {err:.2}°)");
                // CEN_TOL = 0.05 ↔ 1.5°.
                row.add(&Meas { cen_err: err * CEN_TOL / 1.5, ..Default::default() }, || format!("ângulo {ang}° anel {r0:.0}–{r1:.0}:"));
            }
        }
        c.rows.push(row);
        c.fp = saved_fp;
        c.r.set_tuning(saved_t);
        Ok(())
    }

    /// Erro relativo de uma razão medida/física `r` fora da faixa [lo, hi] (0 dentro).
    fn band_err(r: f64, lo: f64, hi: f64) -> f64 {
        if r < lo || r.is_nan() {
            r / lo - 1.0
        } else if r > hi {
            r / hi - 1.0
        } else {
            0.0
        }
    }

    fn instrument_name(i: Instrument) -> &'static str {
        match i {
            Instrument::Compact => "compacto",
            Instrument::Telescope => "telescópio",
            Instrument::Eye => "olho",
        }
    }

    /// PSF do instrumento (passe brilhante) × compressão: energia por canal e centróide.
    fn run_fx(c: &mut Ctx, base: ChunkCase) -> Result<()> {
        let focal = c.focal;
        let kn = kernel_name(c.fp.kernel);
        let saved_fp = c.fp;
        let saved_t = c.r.tuning();
        // Raios e halos cabem no alvo de 512 px a partir do centro.
        let mut t = saved_t;
        t.fx_max_px = 190.0;
        t.force_quads = false;
        c.r.set_tuning(t);
        for inst in [Instrument::Telescope, Instrument::Eye] {
            for comp in [Compression::Faithful, Compression::Compressed] {
                c.fp = FrameParams { instrument: inst, compression: comp, compression_knee: 64.0, ..saved_fp };
                let tag = format!("{kn} {} {}", instrument_name(inst), if comp == Compression::Compressed { "comprimida" } else { "fiel" });
                let mut row = Row::new(format!("{tag}: sem rastro, E = 0.5 … 3e4"), false);
                // Monotonia em E (soma por canal nunca diminui) e determinismo (2º quadro igual):
                // violação (queda ou diferença > 1e-4) registra ±(1 + |x|), que sempre reprova.
                let mut mono = Row::new(format!("{tag}: monotonia em E e determinismo"), false);
                let mut prev: Vec<[f64; 3]> = vec![[0.0; 3]; 4 * TEFFS.len()];
                for &emax in &[0.5, 1.5, 4.0, 30.0, 64.0, 100.0, 300.0, 3000.0, 3e4, 1e6] {
                    if emax > 3e4 && comp == Compression::Faithful {
                        continue;
                    }
                    for (si, &(sx, sy)) in SUBPIX[..4].iter().enumerate() {
                        for (ti, &teff) in TEFFS.iter().enumerate() {
                            let k = ChunkCase { px: 256.0 + sx, py: 256.0 + sy, emax, teff, ..base };
                            let m = chunk_case(c, &k)?;
                            row.route(c.last_routes);
                            if emax <= 3e4 {
                                row.add(&m, || format!("E={emax:e} sub=({sx},{sy}) T={teff}:"));
                            }
                            let m2 = chunk_case(c, &k)?;
                            let p = &mut prev[si * TEFFS.len() + ti];
                            let mut worst = 0.0f64;
                            for i in 0..3 {
                                let drop = (m.sum[i] - p[i]) / p[i].max(1e-30);
                                let diff = (m2.sum[i] - m.sum[i]) / m.sum[i].max(1e-30);
                                // Queda além do ruído de soma em f32 conta como violação.
                                if drop < -1e-4 && drop.abs() > worst.abs() {
                                    worst = drop;
                                }
                                if diff.abs() > 1e-4 && diff.abs() > worst.abs() {
                                    worst = diff;
                                }
                            }
                            *p = m.sum;
                            let v = if worst != 0.0 { worst.signum() * (1.0 + worst.abs()) } else { 0.0 };
                            mono.add(&Meas { sum_err: v, ..Default::default() }, || format!("E={emax:e} sub=({sx},{sy}) T={teff}:"));
                        }
                    }
                }
                c.rows.push(row);
                c.rows.push(mono);
                let mut row = Row::new(format!("{tag}: rastro (rotação) L = 3 … 80 px"), false);
                for &len in &[3.0, 25.0, 80.0] {
                    for &ang_deg in &[0.0f64, 30.0, 90.0, 135.0] {
                        for (ei, &emax) in [30.0, 3000.0].iter().enumerate() {
                            for (si, &(sx, sy)) in SUBPIX[..2].iter().enumerate() {
                                let (px, py) = (256.0 + sx, 256.0 + sy);
                                let view_open = rot_for_trail(ang_deg.to_radians(), len, dir_for_pixel(px, py, focal), focal);
                                let teff = TEFFS[(ei + si) % 3];
                                let k = ChunkCase { px, py, emax, teff, view_open, motion_blur: true, trail_point_max: 24.0, ..base };
                                let m = chunk_case(c, &k)?;
                                row.route(c.last_routes);
                                row.add(&m, || format!("E={emax:e} T={teff} ang={ang_deg}° L={:.2} sub=({sx},{sy}):", m.trail));
                            }
                        }
                    }
                }
                c.rows.push(row);
                let mut row = Row::new(format!("{tag}: near (r = 0.2 e 6 px)"), false);
                for &(r_px, etot) in &[(0.2, 3.0), (0.2, 500.0), (0.2, 1e4), (6.0, 1e3), (6.0, 1e5)] {
                    for &(sx, sy) in &SUBPIX[..3] {
                        for &teff in &[5772.0f32, 3000.0, 30000.0] {
                            let m = near_case(c, 256.0 + sx, 256.0 + sy, r_px, etot, teff, 0.0, false)?;
                            row.add(&m, || format!("r={r_px} E={etot:e} sub=({sx},{sy}) T={teff}:"));
                        }
                    }
                }
                for &len in &[5.0, 40.0] {
                    let m = near_case(c, 256.3, 255.8, 0.2, 2000.0, 5772.0, len, true)?;
                    row.add(&m, || format!("r=0.2 E=2e3 L={len}:"));
                }
                c.rows.push(row);
            }
        }
        // Contador de estrelas comprimidas (RenderStats::compressed_stars, 2 quadros de atraso).
        for (comp, emax, want) in [(Compression::Compressed, 3000.0, 1u32), (Compression::Compressed, 10.0, 0), (Compression::Faithful, 3000.0, 0)] {
            c.fp = FrameParams { instrument: Instrument::Telescope, compression: comp, compression_knee: 64.0, ..saved_fp };
            let k = ChunkCase { px: 200.5, py: 300.25, emax, ..base };
            chunk_case(c, &k)?;
            let fp = c.fp;
            c.r.render(&fp, &[], &[], Vec3::ZERO, None)?;
            c.r.render(&fp, &[], &[], Vec3::ZERO, None)?;
            let got = c.r.stats().compressed_stars;
            if got != want {
                bail!("compressed_stars = {got}, esperado {want} ({comp:?}, E = {emax})");
            }
        }
        println!("{kn}: RenderStats::compressed_stars ok (1 com E = 3000 > joelho 64, 0 abaixo do joelho e 0 com fiel)");
        c.fp = saved_fp;
        c.r.set_tuning(saved_t);
        Ok(())
    }

    /// Nº de pixels acima de 1% de S do modelo ANTIGO (gaussiana com σ alargado pela saturação:
    /// A = 2πσ² = max(E/S, A0), truncada em `cut`), calculado na grade de pixels.
    fn old_model_npix(e: f64, s: f64, sigma0: f64, cut: f64, sub: (f64, f64)) -> u32 {
        let a0 = std::f64::consts::TAU * (sigma0 * sigma0 + 1.0 / 12.0);
        let a = (e / s).max(a0);
        let c = (cut * a / e).min((-1f64).exp());
        let r2 = -(a / std::f64::consts::PI) * c.ln();
        let norm = e / (a * (1.0 - c) - std::f64::consts::PI * r2 * c);
        let h = r2.sqrt().ceil() as i32 + 2;
        let mut n = 0;
        for j in -h..=h {
            for i in -h..=h {
                let (dx, dy) = (i as f64 + 0.5 - sub.0, j as f64 + 0.5 - sub.1);
                let v = norm * ((-(dx * dx + dy * dy) * std::f64::consts::PI / a).exp() - c).max(0.0);
                n += (v > 0.01 * s) as u32;
            }
        }
        n
    }

    /// Compacidade: nº de pixels acima de 1% de S de uma estrela isolada (cor solar; E = energia do
    /// canal mais forte), no centro de um pixel e no canto entre quatro, por modelo.
    fn compactness(c: &mut Ctx, base: ChunkCase) -> Result<()> {
        println!();
        println!("compacidade: nº de pixels com algum canal acima de 1% de S (estrela isolada, cor solar; no centro de um pixel / no canto de 4 pixels)");
        println!("{:>8} {:>16} {:>16} {:>22}", "E/S", "Compact", "Gaussian", "antigo (σ alargado)");
        let saved = c.fp;
        let t = c.r.tuning();
        let subs = [(0.5, 0.5), (0.0, 0.0)];
        for &e in &[1.0, 4.0, 16.0, 60.0, 1000.0] {
            let mut cols = Vec::new();
            for kernel in [Kernel::Compact, Kernel::Gaussian] {
                c.fp.kernel = kernel;
                let mut n = [0u32; 2];
                for (i, sub) in subs.into_iter().enumerate() {
                    let k = ChunkCase { px: 256.0 + sub.0, py: 256.0 + sub.1, emax: e * saved.saturation_level as f64, ..base };
                    n[i] = chunk_case(c, &k)?.npix;
                }
                cols.push(format!("{} / {}", n[0], n[1]));
            }
            let s = saved.saturation_level as f64;
            let old: Vec<u32> = subs.into_iter().map(|sub| old_model_npix(e * s, s, saved.psf_sigma_px as f64, t.kernel_cut as f64, sub)).collect();
            println!("{:>8} {:>16} {:>16} {:>22}", e, cols[0], cols[1], format!("{} / {}", old[0], old[1]));
        }
        c.fp = saved;
        Ok(())
    }

    pub fn run(video: &sdl3::VideoSubsystem) -> Result<i32> {
        let cfg = RendererConfig { vsync: false, star_capacity: 1 << 20, hdr_format: HdrFormat::Rgba32F, validation: true, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render selftest", W, H, true, cfg)?;
        let (w, h) = gfx.renderer.extent();
        if (w, h) != (W, H) {
            bail!("a janela oculta saiu {w}x{h}, esperado {W}x{H}");
        }
        println!("GPU: {}", gfx.renderer.device_name());
        let lut = sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K);
        gfx.renderer.set_color_lut(&lut);
        let mut fp = default_frame(photometry::exposure_scale(6.0) as f32);
        // Os casos dão a energia do canal MAIS FORTE (≥ 1.05e-4); o corte é em energia V
        // (sem cor): 1e-4/maior canal da LUT deixa passar todas as cores.
        fp.e_cut_v = 1e-4 / lut_max(&lut);
        fp.m_lim = m_lim_for(fp.exposure_scale, fp.e_cut_v);
        // Os casos do kernel (pico ≤ S, centróide) são com o núcleo só; a PSF do instrumento tem casos próprios.
        fp.instrument = Instrument::Compact;
        let focal = 0.5 * H as f64 / (0.5 * fp.fov_y as f64).tan();
        println!("alvo {W}x{H} RGBA32F, e_cut_v {:.0e}, sigma0 {}, S {}", fp.e_cut_v, fp.psf_sigma_px, fp.saturation_level);
        let mut c = Ctx { r: &mut gfx.renderer, lut, fp, focal, rows: Vec::new(), last_routes: [0; 3] };
        let base = ChunkCase {
            px: 0.0,
            py: 0.0,
            emax: 0.0,
            teff: 5772.0,
            dist: 37.0,
            offset_now: Vec3::new(3.0, -2.0, -11.0),
            offset_open: Vec3::new(3.0, -2.0, -11.0),
            view_open: Mat3::IDENTITY,
            motion_blur: false,
            force_quads: false,
            trail_point_max: 12.0,
            bright_count: 1,
        };
        for kernel in [Kernel::Compact, Kernel::Gaussian] {
            c.fp.kernel = kernel;
            let mut fpm = c.fp;
            fpm.motion_blur = true;
            println!(
                "kernel {:?} [{}]: limiar de quad grande {:.1} (energia sem cor), com motion blur {:.1}",
                kernel,
                kernel_name(kernel),
                c.r.bright_energy_threshold(&c.fp),
                c.r.bright_energy_threshold(&fpm)
            );
            // SV_SELFTEST_FX_ONLY=1: só os casos da PSF do instrumento (iteração rápida).
            if env_f64("SV_SELFTEST_FX_ONLY", 0.0) == 0.0 {
                run_kernel(&mut c, base)?;
            }
            run_fx(&mut c, base)?;
        }
        c.fp.kernel = Kernel::Compact;
        run_psf_checks(&mut c, base)?;

        // Tabela.
        println!();
        println!(
            "{:<58} {:>5} {:>10} {:>10} {:>11} {:>9} {:>14}  {}",
            "caso (C = Compact, G = Gaussian)", "n", "|soma|máx", "|soma|méd", "centro máx", "pico/S", "draws P/PR/Q", ""
        );
        println!("{}", "-".repeat(132));
        let mut fail = 0;
        for r in &c.rows {
            let ok = r.ok();
            if !ok {
                fail += 1;
            }
            println!(
                "{:<58} {:>5} {:>9.3}% {:>9.3}% {:>9.4}px {:>9} {:>14}  {}{}",
                r.label,
                r.n,
                r.max_sum * 100.0,
                r.mean_sum / r.n.max(1) as f64 * 100.0,
                r.max_cen,
                if r.check_peak { format!("{:.4}", r.max_peak) } else { "-".to_string() },
                if r.routes == [0; 3] { "-".to_string() } else { format!("{}/{}/{}", r.routes[0], r.routes[1], r.routes[2]) },
                if ok { "ok" } else { "FALHOU: " },
                if ok { "" } else { &r.worst }
            );
        }
        println!("{}", "-".repeat(132));
        let total: u32 = c.rows.iter().map(|r| r.n).sum();
        println!(
            "{total} casos; limites: soma ≤ {:.0}% por canal, centróide ≤ {CEN_TOL} px por canal, pico ≤ S·(1 + {PEAK_TOL}) nas estrelas isoladas; {fail} linha(s) fora do limite",
            SUM_TOL * 100.0
        );
        println!("(draws P/PR/Q = nº de casos em que o draw foi submetido a pontos / pontos-com-rastro / quads)");
        compactness(&mut c, base)?;
        let mut v = report_validation(c.r);

        // 8. Redimensionamento, minimização e restauração do swapchain.
        let mut extra_fail = 0;
        {
            let fp = c.fp;
            let r = &mut *c.r;
            gfx.window.set_size(640, 360).map_err(|e| anyhow!("SDL_SetWindowSize: {e}"))?;
            let (pw, ph) = gfx.window.size_in_pixels();
            r.resize(pw, ph);
            for _ in 0..3 {
                r.render(&fp, &[], &[], Vec3::ZERO, None)?;
            }
            let after = r.extent();
            r.resize(0, 0);
            let before_frame = r.stats().frame;
            r.render(&fp, &[], &[], Vec3::ZERO, None)?;
            let skipped = r.stats().frame == before_frame && r.extent() == (0, 0);
            r.resize(pw, ph);
            for _ in 0..3 {
                r.render(&fp, &[], &[], Vec3::ZERO, None)?;
            }
            let ok = after == (pw, ph) && skipped && r.extent() == (pw, ph);
            println!(
                "resize: {W}x{H} -> {}x{} -> minimizada (quadro pulado: {skipped}) -> {}x{}  {}",
                after.0,
                after.1,
                r.extent().0,
                r.extent().1,
                if ok { "ok" } else { "FALHOU" }
            );
            extra_fail += !ok as i32;
            v |= report_validation(r);
        }
        drop(gfx);

        // 9. Alvo RGBA16F (só benchmark): readback com conversão half -> f32, nos dois kernels.
        {
            let cfg = RendererConfig { vsync: false, star_capacity: 1 << 16, hdr_format: HdrFormat::Rgba16F, validation: true, ..Default::default() };
            let mut gfx = create_gfx(video, "sv-render selftest 16F", 256, 256, true, cfg)?;
            let r = &mut gfx.renderer;
            r.set_color_lut(&lut);
            let focal = 0.5 * 256.0 / (0.5 * fp.fov_y as f64).tan();
            let mut worst = 0f64;
            for kernel in [Kernel::Compact, Kernel::Gaussian] {
                let fp = FrameParams { kernel, ..fp };
                for &emax in &[1e-2f64, 1.0, 50.0] {
                    let dist = 20.0f64;
                    let dirv = DVec3::new((130.3 - 128.0) / focal, -(126.6 - 128.0) / focal, -1.0).normalize();
                    let lum = (emax * 4.0 * std::f64::consts::PI * dist * dist / fp.exposure_scale as f64) as f32;
                    let star = GpuStar::new((dirv * dist).as_vec3().to_array(), lum, 5772.0);
                    let range = r.alloc_stars(&[star])?;
                    let draw =
                        StarDraw { first: range.first, count: 1, bright_count: 1, min_dist: 19.0, offset_now: Vec3::ZERO, offset_open: Vec3::ZERO, near_radius: 0.0 };
                    r.request_hdr_readback();
                    r.render(&fp, &[draw], &[], Vec3::ZERO, None)?;
                    r.free_stars(range);
                    let p = probe(&r.take_hdr_readback().context("sem readback HDR")?, 0.01);
                    let d2 = Vec3::from_array(star.pos).as_dvec3().length_squared();
                    let e = star.lum_v() as f64 * fp.exposure_scale as f64 / (4.0 * std::f64::consts::PI * d2) * lut_color(&lut, star.packed)[1];
                    worst = worst.max((p.sum[1] / e - 1.0).abs());
                }
            }
            let ok = worst <= SUM_TOL;
            println!("RGBA16F: estrela isolada (2 kernels), |soma| máx {:.3}%  {}", worst * 100.0, if ok { "ok" } else { "FALHOU" });
            extra_fail += !ok as i32;
            v |= report_validation(r);
        }
        Ok((fail > 0 || extra_fail > 0 || v != 0) as i32)
    }

    /// 300k estrelas em 64 chunks espalhadas pela tela: soma total = Σ energias. Exercita a fila de
    /// uploads (orçamento pequeno), draws pulados, near_radius por draw e free/alloc.
    fn field_test(c: &mut Ctx) -> Result<Row> {
        let mut row = Row::new(format!("{} campo 300k estrelas / 64 chunks (soma total)", kernel_name(c.fp.kernel)), false);
        let mut rng = Rng::new(7);
        let exposure = c.fp.exposure_scale as f64;
        let mut tun = c.r.tuning();
        let saved = tun;
        tun.upload_budget_bytes = 1 << 20; // 65k estrelas por quadro: força a fila
        c.r.set_tuning(tun);
        let mut draws = Vec::new();
        let mut ranges: Vec<StarRange> = Vec::new();
        let mut expect = [0f64; 3];
        let mut expect_near_cut = [0f64; 3];
        let near_radius = 12.0f32;
        for chunk in 0..64 {
            let n = 300_000 / 64;
            let origin = DVec3::new(rng.range(-20.0, 20.0), rng.range(-20.0, 20.0), -rng.range(30.0, 60.0));
            let mut stars = Vec::with_capacity(n);
            for _ in 0..n {
                let (px, py) = (rng.range(40.0, W as f64 - 40.0), rng.range(40.0, H as f64 - 40.0));
                let dist = rng.range(8.0, 90.0);
                let world = dir_for_pixel(px, py, c.focal) * dist;
                let emax = 1.1e-4 * (1.0 - rng.f()).powf(-1.0).min(2e3);
                let teff = rng.range(3000.0, 20000.0) as f32;
                let s = GpuStar::new((world - origin).as_vec3().to_array(), (emax * 4.0 * std::f64::consts::PI * dist * dist / exposure) as f32, teff);
                stars.push(s);
            }
            stars.sort_by(|a, b| (b.packed & 0xffff).cmp(&(a.packed & 0xffff)));
            let offset = origin.as_vec3();
            for s in &stars {
                let d2 = (Vec3::from_array(s.pos) + offset).as_dvec3().length_squared();
                let e = s.lum_v() as f64 * exposure / (4.0 * std::f64::consts::PI * d2);
                let col = lut_color(&c.lut, s.packed);
                if e as f32 >= c.fp.e_cut_v {
                    for i in 0..3 {
                        expect[i] += e * col[i];
                        if d2 >= (near_radius as f64).powi(2) {
                            expect_near_cut[i] += e * col[i];
                        }
                    }
                }
            }
            let range = c.r.alloc_stars(&stars)?;
            ranges.push(range);
            draws.push(StarDraw {
                first: range.first,
                count: range.count,
                bright_count: (chunk % 2 == 0) as u32 * range.count,
                min_dist: 7.9,
                offset_now: offset,
                offset_open: offset,
                near_radius: 0.0,
            });
        }
        // Enquanto houver pendentes, alguns draws são pulados; depois a soma tem de fechar.
        let mut frames = 0;
        let mut saw_skip = false;
        loop {
            c.r.render(&c.fp, &draws, &[], Vec3::ZERO, None)?;
            let st = c.r.stats();
            saw_skip |= st.skipped_draws > 0;
            frames += 1;
            if st.pending_upload_stars == 0 && st.skipped_draws == 0 {
                break;
            }
            if frames > 200 {
                bail!("uploads pendentes não terminam");
            }
        }
        if !saw_skip {
            bail!("esperava draws pulados com orçamento de upload de 1 MB");
        }
        let check = |c: &mut Ctx, draws: &[StarDraw], expect: &[f64; 3], what: &str, row: &mut Row| -> Result<()> {
            c.r.request_hdr_readback();
            c.r.render(&c.fp, draws, &[], Vec3::ZERO, None)?;
            let p = probe(&c.r.take_hdr_readback().context("sem readback HDR")?, 0.01);
            let mut se = 0f64;
            for i in 0..3 {
                let x = p.sum[i] / expect[i] - 1.0;
                if x.abs() > se.abs() || x.is_nan() {
                    se = x;
                }
            }
            row.add(&Meas { sum_err: se, ..Default::default() }, || format!("{what}:"));
            Ok(())
        };
        check(c, &draws, &expect, "campo", &mut row)?;
        // near_radius por draw: descarta as estrelas a menos de 12 pc.
        let cut: Vec<StarDraw> = draws.iter().map(|d| StarDraw { near_radius, ..*d }).collect();
        check(c, &cut, &expect_near_cut, "campo com near_radius", &mut row)?;
        // Libera metade, realoca (reuso do espaço) e confere de novo.
        let mut expect2 = expect;
        let _ = &mut expect2;
        for i in (0..64).step_by(2) {
            c.r.free_stars(ranges[i]);
        }
        let kept: Vec<StarDraw> = draws.iter().enumerate().filter(|(i, _)| i % 2 == 1).map(|(_, d)| *d).collect();
        for _ in 0..3 {
            c.r.render(&c.fp, &kept, &[], Vec3::ZERO, None)?;
        }
        let used_before = c.r.stats().stars_allocated;
        let filler = vec![GpuStar::new([0.0, 0.0, -50.0], 1e-12, 5000.0); 4000];
        let mut fill_ranges = Vec::new();
        for _ in 0..32 {
            fill_ranges.push(c.r.alloc_stars(&filler)?);
        }
        if c.r.stats().largest_free_range == 0 || used_before != 300_000 / 64 * 32 {
            bail!("alocador: contagem inesperada ({used_before})");
        }
        // Soma só dos chunks mantidos (os "filler" ficam abaixo de e_cut_v e não são desenhados).
        let mut expect_kept = [0f64; 3];
        {
            // Recalcula a partir da diferença: desenha só os mantidos duas vezes (antes/depois do realoc).
            c.r.request_hdr_readback();
            c.r.render(&c.fp, &kept, &[], Vec3::ZERO, None)?;
            let p = probe(&c.r.take_hdr_readback().context("sem readback HDR")?, 0.01);
            expect_kept.copy_from_slice(&p.sum);
        }
        for _ in 0..4 {
            c.r.render(&c.fp, &kept, &[], Vec3::ZERO, None)?;
        }
        check(c, &kept, &expect_kept, "após free/realloc", &mut row)?;
        for r in fill_ranges {
            c.r.free_stars(r);
        }
        for i in (1..64).step_by(2) {
            c.r.free_stars(ranges[i]);
        }
        for _ in 0..3 {
            c.r.render(&c.fp, &[], &[], Vec3::ZERO, None)?;
        }
        if c.r.stats().stars_allocated != 0 {
            bail!("alocador: sobraram {} estrelas alocadas", c.r.stats().stars_allocated);
        }
        c.r.set_tuning(saved);
        Ok(row)
    }
}

// ---------------------------------------------------------------------------------------------
// Campo sintético (screenshot e modo interativo)
// ---------------------------------------------------------------------------------------------
mod scene {
    use super::*;

    pub struct Chunk {
        pub origin: DVec3,
        pub half: DVec3,
        pub range: StarRange,
        /// Luminosidades (decodificadas) em ordem decrescente, para os cortes por prefixo.
        pub lums: Vec<f32>,
    }

    pub struct Scene {
        pub chunks: Vec<Chunk>,
        pub near: Vec<(DVec3, f32, f32, f32)>, // posição de mundo, lum, raio (pc), teff
        pub draws: Vec<StarDraw>,
        pub near_gpu: Vec<NearStar>,
    }

    /// ~`n` estrelas num disco galáctico em miniatura, em chunks de uma grade XY.
    pub fn build(r: &mut Renderer, n: usize, seed: u64) -> Result<Scene> {
        let lut = sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K);
        r.set_color_lut(&lut);
        let mut rng = Rng::new(seed);
        const GRID: usize = 24;
        const R_MAX: f64 = 2400.0;
        let cell = 2.0 * R_MAX / GRID as f64;
        let mut cells: Vec<Vec<(DVec3, f32, f32)>> = vec![Vec::new(); GRID * GRID];
        for _ in 0..n {
            // Disco exponencial (escala 700 pc) com espessura sech²-ish (escala 60 pc) + bojo fraco.
            let rad = loop {
                let x = -700.0 * (1.0 - rng.f()).ln() - 700.0 * (1.0 - rng.f()).ln();
                if x < R_MAX * 0.98 {
                    break x;
                }
            };
            let phi = rng.range(0.0, std::f64::consts::TAU);
            let z = 60.0 * rng.normal() * (0.4 + 0.6 * rng.f());
            let p = DVec3::new(rad * phi.cos(), rad * phi.sin(), z);
            // Luminosidade log-distribuída (muitas anãs, poucas gigantes) e temperatura coerente.
            let u = rng.f();
            let logl = if u < 0.90 {
                -3.0 + 3.0 * rng.f().powf(1.5)
            } else if u < 0.99 {
                rng.range(0.0, 1.5)
            } else if u < 0.999 {
                rng.range(1.5, 3.0)
            } else {
                rng.range(3.0, 4.5)
            };
            let giant = rng.f() < 0.35 && logl > 1.2;
            let lum = 10f64.powf(logl);
            let teff = if giant {
                rng.range(3400.0, 5000.0)
            } else {
                (5772.0 * lum.powf(0.14) * rng.range(0.9, 1.1)).clamp(2700.0, 38000.0)
            };
            let ix = (((p.x + R_MAX) / cell) as usize).min(GRID - 1);
            let iy = (((p.y + R_MAX) / cell) as usize).min(GRID - 1);
            cells[iy * GRID + ix].push((p, lum as f32, teff as f32));
        }
        let mut chunks = Vec::new();
        let mut gpu = Vec::new();
        for (i, stars) in cells.iter_mut().enumerate() {
            if stars.is_empty() {
                continue;
            }
            let origin = DVec3::new(-R_MAX + (i % GRID) as f64 * cell + 0.5 * cell, -R_MAX + (i / GRID) as f64 * cell + 0.5 * cell, 0.0);
            gpu.clear();
            gpu.extend(stars.iter().map(|&(p, l, t)| GpuStar::new((p - origin).as_vec3().to_array(), l, t)));
            gpu.sort_by(|a, b| (b.packed & 0xffff).cmp(&(a.packed & 0xffff)));
            let range = r.alloc_stars(&gpu)?;
            chunks.push(Chunk { origin, half: DVec3::new(0.5 * cell, 0.5 * cell, 400.0), range, lums: gpu.iter().map(|s| s.lum_v()).collect() });
        }
        // Estrelas próximas da câmera (que fica em CAMERA): uma gigante vermelha perto o bastante
        // para mostrar disco, e algumas vizinhas brilhantes.
        let near = vec![
            (CAMERA + DVec3::new(6.0e-5, 1.6e-5, 1.2e-5), 400.0, 45.0 * sv_core::frame::RSUN_PC as f32, 3900.0),
            (CAMERA + DVec3::new(1.3, -0.5, 0.35), 1.5, 1.2 * sv_core::frame::RSUN_PC as f32, 6100.0),
            (CAMERA + DVec3::new(2.4, 1.1, -0.6), 25.0, 1.7 * sv_core::frame::RSUN_PC as f32, 9800.0),
            (CAMERA + DVec3::new(0.9, 0.25, -0.3), 0.02, 0.3 * sv_core::frame::RSUN_PC as f32, 3300.0),
            (CAMERA + DVec3::new(3.0, -1.6, 0.9), 60.0, 6.0 * sv_core::frame::RSUN_PC as f32, 15000.0),
        ];
        Ok(Scene { chunks, near, draws: Vec::new(), near_gpu: Vec::new() })
    }

    pub const CAMERA: DVec3 = DVec3::new(-900.0, 0.0, 12.0);

    /// Rotação mundo→câmera olhando na direção `yaw` (em torno de +Z) com inclinação `pitch`.
    pub fn view(yaw: f64, pitch: f64) -> Mat3 {
        let fwd = DVec3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin());
        let right = fwd.cross(DVec3::Z).normalize();
        let up = right.cross(fwd);
        // Linhas = eixos da câmera em coordenadas de mundo (+X direita, +Y cima, −Z frente).
        Mat3::from_cols(right.as_vec3(), up.as_vec3(), (-fwd).as_vec3()).transpose()
    }

    /// Monta os draws do quadro: culling de frustum por chunk (esfera) e cortes por prefixo.
    pub fn update(s: &mut Scene, r: &Renderer, fp: &FrameParams, cam_now: DVec3, cam_open: DVec3, aspect: f32) {
        s.draws.clear();
        let bright = r.bright_energy_threshold(fp) as f64;
        let k = fp.exposure_scale as f64 / (4.0 * std::f64::consts::PI);
        let view = fp.view_now.as_dmat3();
        let tan_y = (0.5 * fp.fov_y as f64).tan();
        let tan_x = tan_y * aspect as f64;
        for c in &s.chunks {
            let rel = c.origin - cam_now;
            let pc = view * rel;
            let radius = c.half.length();
            // Frustum (4 planos laterais) contra a esfera envolvente.
            let depth = -pc.z;
            let nx = (1.0 + tan_x * tan_x).sqrt();
            let ny = (1.0 + tan_y * tan_y).sqrt();
            if depth < -radius || (pc.x.abs() - depth * tan_x) / nx > radius || (pc.y.abs() - depth * tan_y) / ny > radius {
                continue;
            }
            let q = rel.abs() - c.half;
            let min_dist = q.max(DVec3::ZERO).length();
            let md2 = (min_dist * min_dist).max(1e-12);
            // lum · k / d² ≥ e_cut_v  ⇔  lum ≥ e_cut_v · d² / k (a extinção só diminui a energia)
            let lum_min = fp.e_cut_v as f64 * md2 / k;
            let count = c.lums.partition_point(|&l| l as f64 >= lum_min * 0.98) as u32;
            if count == 0 {
                continue;
            }
            let lum_bright = bright * md2 / k;
            let bright_count = c.lums.partition_point(|&l| l as f64 >= lum_bright) as u32;
            s.draws.push(StarDraw {
                first: c.range.first,
                count: count.min(c.range.count),
                bright_count,
                min_dist: min_dist as f32,
                offset_now: rel.as_vec3(),
                offset_open: (c.origin - cam_open).as_vec3(),
                near_radius: 0.0,
            });
        }
        s.near_gpu.clear();
        s.near_gpu.extend(s.near.iter().map(|&(p, lum_v, radius_pc, teff)| NearStar {
            pos: (p - cam_now).as_vec3().to_array(),
            lum_v,
            radius_pc,
            teff,
            _pad: [0.0; 2],
        }));
    }

    pub struct Hud {
        ctx: egui::Context,
    }

    impl Hud {
        pub fn new() -> Self {
            Hud { ctx: egui::Context::default() }
        }
        pub fn frame(&self, w: u32, h: u32, lines: &[String]) -> UiFrame {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(w as f32, h as f32))),
                ..Default::default()
            };
            let out = self.ctx.run_ui(input, |ui| {
                egui::Window::new("sv-render").default_pos([12.0, 12.0]).resizable(false).show(ui.ctx(), |ui| {
                    for l in lines {
                        ui.monospace(l);
                    }
                });
            });
            UiFrame {
                primitives: self.ctx.tessellate(out.shapes, out.pixels_per_point),
                textures_delta: out.textures_delta,
                pixels_per_point: out.pixels_per_point,
            }
        }
    }

    pub fn stats_lines(r: &Renderer, extra: &str) -> Vec<String> {
        let s = r.stats();
        vec![
            extra.to_string(),
            format!(
                "GPU total {:6.2} ms  (upload {:.2}, pontos {:.2}, pontos-rastro {:.2}, quads {:.2}, near {:.2}, comp {:.2})",
                s.gpu_total_ms, s.gpu_upload_ms, s.gpu_points_ms, s.gpu_trail_points_ms, s.gpu_quads_ms, s.gpu_near_ms, s.gpu_composite_ms
            ),
            format!("CPU render {:5.2} ms", s.cpu_render_ms),
            format!("draws: {} pontos, {} pontos-rastro, {} quads, {} pulados", s.point_draws, s.trail_point_draws, s.quad_draws, s.skipped_draws),
            format!(
                "estrelas: {:.2}M pontos, {:.2}M pontos-rastro, {:.2}M quads, {} near",
                s.point_stars as f64 / 1e6,
                s.trail_point_stars as f64 / 1e6,
                s.quad_stars as f64 / 1e6,
                s.near_stars
            ),
            format!("residentes {:.2}M / {:.0}M, pendentes {}", s.stars_allocated as f64 / 1e6, s.star_capacity as f64 / 1e6, s.pending_upload_stars),
            format!("memória GPU {} MB", s.gpu_memory_bytes >> 20),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn screenshot(video: &sdl3::VideoSubsystem, path: PathBuf, frames: u32, motion_blur: bool, ui: bool, w: u32, h: u32, m_white: Option<f64>, spin: f64, kernel: Kernel) -> Result<i32> {
        let cfg = RendererConfig { vsync: false, star_capacity: 4 << 20, validation: true, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render screenshot", w, h, true, cfg)?;
        let r = &mut gfx.renderer;
        let (w, h) = r.extent();
        let mut scene = build(r, 2_000_000, 42)?;
        let mut fp = default_frame(photometry::exposure_scale(m_white.unwrap_or(5.0)) as f32);
        fp.motion_blur = motion_blur;
        fp.kernel = kernel;
        let hud = Hud::new();
        let frames = frames.max(4);
        for i in 0..frames {
            // Câmera girando devagar e andando; o obturador (180°) cobre metade do intervalo.
            let t = i as f64;
            let yaw = |t: f64| 0.35 + spin * (t - frames as f64 + 1.0);
            let cam = |t: f64| CAMERA + DVec3::new(1.5e-7, 3e-7, 0.0) * t;
            fp.view_now = view(yaw(t), 0.05);
            fp.view_open = view(yaw(t - 0.5), 0.05);
            update(&mut scene, r, &fp, cam(t), cam(t - 0.5), w as f32 / h as f32);
            if i + 1 == frames {
                r.request_screenshot(path.clone());
            }
            let ui_frame = ui.then(|| hud.frame(w, h, &stats_lines(r, &format!("quadro {i}"))));
            r.render(&fp, &scene.draws, &scene.near_gpu, (cam(t) - cam(t - 0.5)).as_vec3(), ui_frame)?;
        }
        for l in stats_lines(r, &format!("{w}x{h}, {} quadros, kernel {:?}", frames, kernel)) {
            println!("{l}");
        }
        Ok(report_validation(r))
    }

    /// Mostruário do kernel: grade de estrelas isoladas, colunas = energia do canal mais forte
    /// (E/S de 0.25 a 1000), linhas = temperatura (2500 K a 40000 K), posições sub-pixel variadas.
    /// Com `trail_px` > 0 a câmera gira durante o obturador (rastro de ~trail_px no ângulo dado).
    /// Devolve (código, largura, altura) da imagem.
    pub fn showcase(video: &sdl3::VideoSubsystem, path: PathBuf, kernel: Kernel, trail_px: f64, angle_deg: f64) -> Result<(i32, u32, u32)> {
        const ENERGIES: [f64; 9] = [0.25, 1.0, 2.0, 4.0, 8.0, 16.0, 60.0, 250.0, 1000.0];
        const TEFFS: [f32; 6] = [2500.0, 3500.0, 5772.0, 9000.0, 15000.0, 40000.0];
        let pitch = 44.0 + trail_px.ceil();
        let (w, h) = ((ENERGIES.len() as f64 * pitch) as u32 + 8, (TEFFS.len() as f64 * pitch) as u32 + 8);
        let cfg = RendererConfig { vsync: false, star_capacity: 1 << 16, validation: true, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render showcase", w, h, true, cfg)?;
        let r = &mut gfx.renderer;
        let (w, h) = r.extent();
        let lut = sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K);
        r.set_color_lut(&lut);
        let mut fp = default_frame(1.0);
        fp.kernel = kernel;
        fp.dither = false;
        let focal = 0.5 * h as f64 / (0.5 * fp.fov_y as f64).tan();
        if trail_px > 0.0 {
            // Giro em torno do eixo perpendicular (na tela) à direção do rastro.
            let a = angle_deg.to_radians();
            let axis = Vec3::new(a.sin() as f32, a.cos() as f32, 0.0);
            fp.motion_blur = true;
            fp.view_open = Mat3::from_axis_angle(axis, (trail_px / focal) as f32);
        }
        let dist = 10.0f64;
        let mut stars = Vec::new();
        for (j, &teff) in TEFFS.iter().enumerate() {
            for (i, &e) in ENERGIES.iter().enumerate() {
                // Sub-pixel diferente em cada célula (inclui centro de pixel e canto de 4 pixels).
                let sub = [(0.5, 0.5), (0.0, 0.0), (0.3, 0.7), (0.75, 0.2), (0.5, 0.0)][(i + 2 * j) % 5];
                let px = 4.0 + ((i as f64 + 0.5) * pitch).floor() + sub.0;
                let py = 4.0 + ((j as f64 + 0.5) * pitch).floor() + sub.1;
                let dir = DVec3::new((px - 0.5 * w as f64) / focal, -(py - 0.5 * h as f64) / focal, -1.0).normalize();
                let probe = GpuStar::new([0.0; 3], 1.0, teff);
                let c = lut_color(&lut, probe.packed);
                let cmax = c[0].max(c[1]).max(c[2]);
                let lum = e / cmax * 4.0 * std::f64::consts::PI * dist * dist / fp.exposure_scale as f64;
                stars.push(GpuStar::new((dir * dist).as_vec3().to_array(), lum as f32, teff));
            }
        }
        let range = r.alloc_stars(&stars)?;
        let draws = [StarDraw { first: range.first, count: range.count, bright_count: range.count, min_dist: dist as f32 * 0.9, offset_now: Vec3::ZERO, offset_open: Vec3::ZERO, near_radius: 0.0 }];
        for i in 0..6 {
            if i == 5 {
                r.request_screenshot(path.clone());
            }
            r.render(&fp, &draws, &[], Vec3::ZERO, None)?;
        }
        // Mais um quadro para o PNG do anterior ser gravado.
        r.render(&fp, &draws, &[], Vec3::ZERO, None)?;
        let s = r.stats();
        println!(
            "mostruário {w}x{h}, kernel {:?}, rastro {trail_px} px a {angle_deg}°: colunas E/S = {:?}; linhas T = {:?} K; draws p/pr/q = {}/{}/{}",
            kernel, ENERGIES, TEFFS, s.point_draws, s.trail_point_draws, s.quad_draws
        );
        Ok((report_validation(r), w, h))
    }

    pub fn interactive(video: &sdl3::VideoSubsystem, pump: &mut sdl3::EventPump, hidden: bool, max_frames: Option<u64>, kernel: Kernel) -> Result<i32> {
        use sdl3::event::{Event, WindowEvent};
        use sdl3::keyboard::Keycode;
        let cfg = RendererConfig { vsync: true, star_capacity: 8 << 20, validation: cfg!(debug_assertions) || hidden, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render — starfield (Esc sai; K kernel; M motion blur; T tonemap; +/- exposição; Espaço pausa)", 1600, 900, hidden, cfg)?;
        let mut scene = build(&mut gfx.renderer, 2_000_000, 42)?;
        let mut frame_no = 0u64;
        let mut m_white = 5.0f64;
        let mut fp = default_frame(photometry::exposure_scale(m_white) as f32);
        fp.kernel = kernel;
        let hud = Hud::new();
        let mut t = 0f64;
        let mut paused = false;
        let mut last = Instant::now();
        let mut fps = 0.0f64;
        'main: loop {
            frame_no += 1;
            if max_frames.is_some_and(|m| frame_no > m) {
                break;
            }
            if hidden && frame_no % 40 == 20 {
                fp.motion_blur = !fp.motion_blur;
            }
            if hidden && frame_no % 80 == 60 {
                fp.kernel = if fp.kernel == Kernel::Compact { Kernel::Gaussian } else { Kernel::Compact };
            }
            for ev in pump.poll_iter() {
                match ev {
                    Event::Quit { .. } | Event::KeyDown { keycode: Some(Keycode::Escape), .. } => break 'main,
                    Event::KeyDown { keycode: Some(k), repeat: false, .. } => match k {
                        Keycode::M => fp.motion_blur = !fp.motion_blur,
                        Keycode::K => fp.kernel = if fp.kernel == Kernel::Compact { Kernel::Gaussian } else { Kernel::Compact },
                        Keycode::T => fp.tonemap = if fp.tonemap == Tonemap::Clip { Tonemap::HuePreserve } else { Tonemap::Clip },
                        Keycode::Space => paused = !paused,
                        Keycode::Equals | Keycode::KpPlus => m_white += 0.5,
                        Keycode::Minus | Keycode::KpMinus => m_white -= 0.5,
                        _ => {}
                    },
                    Event::Window { win_event: WindowEvent::PixelSizeChanged(..) | WindowEvent::Resized(..) | WindowEvent::Minimized | WindowEvent::Restored, .. } => {
                        let (w, h) = gfx.window.size_in_pixels();
                        let minimized = gfx.window.is_minimized();
                        gfx.renderer.resize(if minimized { 0 } else { w }, if minimized { 0 } else { h });
                    }
                    _ => {}
                }
            }
            let dt = last.elapsed().as_secs_f64();
            last = Instant::now();
            fps = if fps == 0.0 { 1.0 / dt.max(1e-6) } else { fps * 0.95 + 0.05 / dt.max(1e-6) };
            let prev_t = t;
            if !paused {
                t += dt;
            }
            let (w, h) = gfx.renderer.extent();
            if w == 0 {
                std::thread::sleep(std::time::Duration::from_millis(50));
                gfx.renderer.render(&fp, &[], &[], Vec3::ZERO, None)?;
                continue;
            }
            fp.exposure_scale = photometry::exposure_scale(m_white) as f32;
            let yaw = |t: f64| 0.35 + 0.06 * t;
            let cam = |t: f64| CAMERA + DVec3::new(2e-6, 4e-6, 0.0) * t;
            let t_open = t - 0.5 * (t - prev_t);
            fp.view_now = view(yaw(t), 0.05 + 0.1 * (0.2 * t).sin());
            fp.view_open = view(yaw(t_open), 0.05 + 0.1 * (0.2 * t_open).sin());
            update(&mut scene, &gfx.renderer, &fp, cam(t), cam(t_open), w as f32 / h as f32);
            let lines = stats_lines(
                &gfx.renderer,
                &format!("{fps:5.1} fps  m_white {m_white:.1}  kernel {:?}  motion blur {}  tonemap {:?}", fp.kernel, if fp.motion_blur { "ON" } else { "off" }, fp.tonemap),
            );
            let ui = hud.frame(w, h, &lines);
            gfx.renderer.render(&fp, &scene.draws, &scene.near_gpu, (cam(t) - cam(t_open)).as_vec3(), Some(ui))?;
        }
        Ok(report_validation(&gfx.renderer))
    }
}

// ---------------------------------------------------------------------------------------------
// --bench
// ---------------------------------------------------------------------------------------------
mod bench {
    use super::*;

    struct Field {
        draws: Vec<StarDraw>,
        ranges: Vec<StarRange>,
        /// Tempo total dentro de `alloc_stars` (alocador de ranges + cópia para o staging/fila).
        alloc_s: f64,
    }

    /// `n` estrelas TODAS visíveis (dentro do frustum, acima de e_cut_v), em chunks de ~8192 estrelas
    /// que ocupam ladrilhos da tela; energias em lei de potência N(>E) ∝ 1/E a partir de e_cut_v.
    fn build(r: &mut Renderer, n: usize, fp: &FrameParams, w: u32, h: u32) -> Result<Field> {
        let per_chunk = env_f64("SV_BENCH_CHUNK", 8192.0) as usize;
        let n_chunks = n.div_ceil(per_chunk);
        let aspect = w as f64 / h as f64;
        let ty = ((n_chunks as f64 / aspect).sqrt().ceil() as usize).max(1);
        let tx = n_chunks.div_ceil(ty);
        let focal = 0.5 * h as f64 / (0.5 * fp.fov_y as f64).tan();
        let exposure = fp.exposure_scale as f64;
        // Limiar de "grande" mais baixo entre os dois kernels, com e sem motion blur: o mesmo campo
        // (e o mesmo prefixo bright_count) serve a todas as medidas.
        let mut bright = f64::INFINITY;
        for kernel in [Kernel::Compact, Kernel::Gaussian] {
            for motion_blur in [false, true] {
                bright = bright.min(r.bright_energy_threshold(&FrameParams { kernel, motion_blur, ..*fp }) as f64);
            }
        }
        let mut rng = Rng::new(1234);
        let mut field = Field { draws: Vec::with_capacity(n_chunks), ranges: Vec::with_capacity(n_chunks), alloc_s: 0.0 };
        let mut stars: Vec<GpuStar> = Vec::with_capacity(per_chunk);
        let mut left = n;
        for ci in 0..n_chunks {
            let count = per_chunk.min(left);
            left -= count;
            let (ix, iy) = (ci % tx, ci / tx);
            let (mut x0, mut x1) = (ix as f64 * w as f64 / tx as f64, (ix + 1) as f64 * w as f64 / tx as f64);
            let (mut y0, mut y1) = (iy as f64 * h as f64 / ty as f64, (iy + 1) as f64 * h as f64 / ty as f64);
            // SV_BENCH_SCATTER=1: cada chunk espalhado pela tela inteira (em vez de um ladrilho).
            if env_f64("SV_BENCH_SCATTER", 0.0) != 0.0 {
                (x0, x1, y0, y1) = (0.0, w as f64, 0.0, h as f64);
            }
            // SV_BENCH_TILE=k: cada chunk cobre uma região k× maior (ou menor) que o seu ladrilho.
            let k = env_f64("SV_BENCH_TILE", 1.0);
            if k != 1.0 {
                let (cx, cy, hx, hy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0) * k, 0.5 * (y1 - y0) * k);
                (x0, x1, y0, y1) = ((cx - hx).max(0.0), (cx + hx).min(w as f64), (cy - hy).max(0.0), (cy + hy).min(h as f64));
            }
            let center_dir = DVec3::new((0.5 * (x0 + x1) - 0.5 * w as f64) / focal, -(0.5 * (y0 + y1) - 0.5 * h as f64) / focal, -1.0).normalize();
            let origin = center_dir * 250.0;
            stars.clear();
            let mut n_bright = 0u32;
            for _ in 0..count {
                let (px, py) = (rng.range(x0, x1), rng.range(y0, y1));
                let dist = rng.range(100.0, 400.0);
                let dir = DVec3::new((px - 0.5 * w as f64) / focal, -(py - 0.5 * h as f64) / focal, -1.0).normalize();
                let e = (1.3e-4 / (1.0 - rng.f())).min(env_f64("SV_BENCH_ECAP", 1e3));
                let lum = e * 4.0 * std::f64::consts::PI * dist * dist / exposure;
                let teff = 2800.0 * (12.0f64).powf(rng.f() * rng.f());
                n_bright += (e * 1.3 > bright) as u32;
                stars.push(GpuStar::new((dir * dist - origin).as_vec3().to_array(), lum as f32, teff as f32));
            }
            stars.sort_by(|a, b| (b.packed & 0xffff).cmp(&(a.packed & 0xffff)));
            // SV_BENCH_SORT=1: ordem espacial (Morton na tela) em vez de luminosidade (experimento).
            if env_f64("SV_BENCH_SORT", 0.0) != 0.0 {
                let key = |s: &GpuStar| {
                    let p = (Vec3::from_array(s.pos) + origin.as_vec3()).as_dvec3();
                    let (x, y) = ((0.5 * w as f64 + p.x / -p.z * focal) as u32, (0.5 * h as f64 - p.y / -p.z * focal) as u32);
                    let spread = |mut v: u32| {
                        v &= 0xffff;
                        v = (v | (v << 8)) & 0x00ff00ff;
                        v = (v | (v << 4)) & 0x0f0f0f0f;
                        v = (v | (v << 2)) & 0x33333333;
                        (v | (v << 1)) & 0x55555555
                    };
                    spread(x) | (spread(y) << 1)
                };
                stars.sort_by_key(key);
            }
            let t0 = Instant::now();
            let range = r.alloc_stars(&stars)?;
            field.alloc_s += t0.elapsed().as_secs_f64();
            field.ranges.push(range);
            field.draws.push(StarDraw {
                first: range.first,
                count: range.count,
                // Prefixo conservador: as mais luminosas primeiro (a distância varia até 4×).
                bright_count: (n_bright * 16 + 16).min(range.count),
                min_dist: 100.0,
                offset_now: origin.as_vec3(),
                offset_open: origin.as_vec3(),
                near_radius: 0.0,
            });
        }
        Ok(field)
    }

    #[derive(Default, Clone, Copy)]
    struct Timing {
        trail: f64,
        points: f64,
        quads: f64,
        comp: f64,
        total: f64,
        wall: f64,
        cpu: f64,
    }

    fn measure(r: &mut Renderer, fp: &FrameParams, draws: &[StarDraw], frames: u32) -> Result<Timing> {
        // Aquecimento: termina uploads e estabiliza.
        let mut guard = 0;
        loop {
            r.render(fp, draws, &[], Vec3::ZERO, None)?;
            guard += 1;
            if r.stats().pending_upload_stars == 0 && r.stats().uploaded_bytes == 0 && guard >= 8 {
                break;
            }
            if guard > 5000 {
                bail!("uploads não terminam");
            }
        }
        let mut t = Timing::default();
        let start = Instant::now();
        for _ in 0..frames {
            r.render(fp, draws, &[], Vec3::ZERO, None)?;
            let s = r.stats();
            t.points += s.gpu_points_ms as f64;
            t.trail += s.gpu_trail_points_ms as f64;
            t.quads += s.gpu_quads_ms as f64;
            t.comp += s.gpu_composite_ms as f64;
            t.total += s.gpu_total_ms as f64;
            t.cpu += s.cpu_render_ms as f64;
        }
        t.wall = start.elapsed().as_secs_f64() * 1e3;
        let n = frames as f64;
        Ok(Timing { trail: t.trail / n, points: t.points / n, quads: t.quads / n, comp: t.comp / n, total: t.total / n, wall: t.wall / n, cpu: t.cpu / n })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(video: &sdl3::VideoSubsystem, w: u32, h: u32, sizes_m: &[f64], formats: &[u32], kernels: &[Kernel], frames: u32, validation: bool) -> Result<i32> {
        let mut code = 0;
        let mut lines = Vec::new();
        let mut upload_lines = Vec::new();
        for &fmt in formats {
            let hdr_format = if fmt == 16 { HdrFormat::Rgba16F } else { HdrFormat::Rgba32F };
            let cfg = RendererConfig { vsync: false, star_capacity: 32 << 20, hdr_format, validation, ..Default::default() };
            let mut gfx = create_gfx(video, "sv-render bench", w, h, true, cfg)?;
            let r = &mut gfx.renderer;
            let (rw, rh) = r.extent();
            if lines.is_empty() {
                println!("GPU: {}; alvo {rw}x{rh} (pedido {w}x{h}); {frames} quadros por medida", r.device_name());
            }
            let mut tun = r.tuning();
            tun.upload_budget_bytes = 16 << 20;
            r.set_tuning(tun);
            let base_tun = tun;
            let mut fp = default_frame(photometry::exposure_scale(6.0) as f32);
            // Botões de experimento (só para investigar custos): SV_BENCH_EMIN troca o corte
            // e_cut_v no desenho (ex.: 1e9 descarta tudo no vertex shader = custo só de vértices);
            // SV_BENCH_ECAP limita a energia gerada (ex.: 4e-4 = só splats bilineares).
            let scene_fp = fp;
            fp.e_cut_v = env_f64("SV_BENCH_EMIN", fp.e_cut_v as f64) as f32;
            // SV_BENCH_DUST=1: poeira ligada (câmera no Sol; uma amostra do campo de extinção por
            // estrela no vertex shader). O campo é montado no 1º quadro e fica parado.
            if env_f64("SV_BENCH_DUST", 0.0) != 0.0 {
                fp.dust = true;
                fp.camera_pos = sv_core::frame::SUN_POS;
                if lines.is_empty() {
                    println!("poeira LIGADA (SV_BENCH_DUST)");
                }
            }
            for &m in sizes_m {
                let n = (m * 1e6) as usize;
                let field = build(r, n, &scene_fp, rw, rh)?;
                // Streaming: quadros (sem desenhar nada) até a fila de uploads esvaziar.
                {
                    let (mut k, mut gpu_up, mut max_up) = (0u32, 0f64, 0f64);
                    let t0 = Instant::now();
                    loop {
                        r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                        k += 1;
                        let s = r.stats();
                        gpu_up += s.gpu_upload_ms as f64;
                        max_up = max_up.max(s.gpu_upload_ms as f64);
                        if s.pending_upload_stars == 0 || k > 5000 {
                            break;
                        }
                    }
                    let wall = t0.elapsed().as_secs_f64() * 1e3;
                    let mb = n as f64 * 16.0 / 1048576.0;
                    let line = format!(
                        "upload {m:>4.1}M RGBA{fmt}F: {mb:.0} MB em {} ranges; alloc_stars {:.1} ms no total ({:.2} GB/s, {:.1} µs/range); fila esvaziou em {k} quadros de 16 MB: GPU {:.3} ms/quadro (máx {:.3}), parede {:.2} ms/quadro",
                        field.ranges.len(),
                        field.alloc_s * 1e3,
                        mb / 1024.0 / field.alloc_s,
                        field.alloc_s * 1e6 / field.ranges.len() as f64,
                        gpu_up / k as f64,
                        max_up,
                        wall / k as f64,
                    );
                    println!("{line}");
                    upload_lines.push(line);
                }
                for mode in ["pontos", "tudo-em-quads", "mb 3px (pontos)", "mb 3px (quads)", "mb 10px (pontos)", "mb 10px (quads)"] {
                    if std::env::var("SV_BENCH_MODES").is_ok_and(|m| !m.split(',').any(|x| mode.starts_with(x))) {
                        continue;
                    }
                    for &kernel in kernels {
                    let mut fp = fp;
                    fp.kernel = kernel;
                    let mut tun = base_tun;
                    tun.force_quads = mode == "tudo-em-quads";
                    tun.trail_point_max_px = if mode.ends_with("(quads)") { 0.0 } else { env_f64("SV_BENCH_TPM", tun.trail_point_max_px as f64) as f32 };
                    tun.point_max_px = env_f64("SV_BENCH_PMAX", tun.point_max_px as f64) as f32;
                    r.set_tuning(tun);
                    if let Some(rest) = mode.strip_prefix("mb ") {
                        // Rotação da câmera durante o obturador: rastro de ~L px no centro da tela
                        // (até ~2.4× isso nos cantos, pela projeção em perspectiva).
                        let len: f32 = rest.split("px").next().unwrap().parse().unwrap();
                        fp.motion_blur = true;
                        let focal = 0.5 * rh as f32 / (0.5 * fp.fov_y).tan();
                        fp.view_open = Mat3::from_rotation_y(len / focal);
                    }
                    let t = measure(r, &fp, &field.draws, frames)?;
                    let st = r.stats();
                    let line = format!(
                        "{:>5.1}M  RGBA{:<3}  {:<8} {:<16} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>9.1}   {:>4}/{:>4}/{:<4} {:>5.2}M/{:>5.2}M/{:<5.2}M",
                        m,
                        if fmt == 16 { "16F" } else { "32F" },
                        format!("{kernel:?}"),
                        mode,
                        t.points,
                        t.trail,
                        t.quads,
                        t.comp,
                        t.total,
                        t.wall,
                        t.cpu,
                        n as f64 / (t.total * 1e-3) / 1e6,
                        st.point_draws,
                        st.trail_point_draws,
                        st.quad_draws,
                        st.point_stars as f64 / 1e6,
                        st.trail_point_stars as f64 / 1e6,
                        st.quad_stars as f64 / 1e6,
                    );
                    println!("{line}");
                    lines.push(line);
                    }
                }
                for range in field.ranges {
                    r.free_stars(range);
                }
                for _ in 0..3 {
                    r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                }
            }
            if validation {
                code |= report_validation(r);
            }
        }
        println!();
        println!("tempos de GPU (timestamp queries) em ms por quadro; parede/CPU em ms; M estrelas/s = N / GPU total");
        println!(
            "{:>6}  {:<7}  {:<8} {:<16} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}   {:<14} {}",
            "N", "formato", "kernel", "modo", "pontos", "p.rastro", "quads", "compos.", "GPU tot", "parede", "CPU", "Mestr/s", "draws p/pr/q", "estrelas p/pr/q"
        );
        for l in &lines {
            println!("{l}");
        }
        println!();
        for l in &upload_lines {
            println!("{l}");
        }
        Ok(code)
    }
}

// ---------------------------------------------------------------------------------------------
// --sky-test / --sky-shots / --sky-bench: extinção, luz não resolvida e conservação de energia,
// contra a referência de CPU do sv-galaxy.
// ---------------------------------------------------------------------------------------------
mod skytest {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use sv_galaxy::{ChunkKey, Galaxy};
    use sv_render::cut_energy_v;

    pub const W: u32 = 1280;
    pub const H: u32 = 720;

    /// Mapa paralelo com ordem preservada (fila dinâmica, sem dependências).
    pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
        let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let next = AtomicUsize::new(0);
        let mut parts: Vec<Vec<(usize, R)>> = Vec::new();
        std::thread::scope(|sc| {
            let hs: Vec<_> = (0..nt)
                .map(|_| {
                    sc.spawn(|| {
                        let mut v = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= items.len() {
                                break;
                            }
                            v.push((i, f(&items[i])));
                        }
                        v
                    })
                })
                .collect();
            for h in hs {
                parts.push(h.join().unwrap());
            }
        });
        let mut all: Vec<(usize, R)> = parts.into_iter().flatten().collect();
        all.sort_by_key(|(i, _)| *i);
        all.into_iter().map(|(_, r)| r).collect()
    }

    /// Rotação mundo→câmera olhando na direção `fwd` (+Y da câmera ≈ +Z de mundo).
    pub fn look_at(fwd: DVec3) -> Mat3 {
        let f = fwd.normalize();
        let up0 = if f.z.abs() > 0.99 { DVec3::Y } else { DVec3::Z };
        let right = f.cross(up0).normalize();
        let up = right.cross(f);
        Mat3::from_cols(right.as_vec3(), up.as_vec3(), (-f).as_vec3()).transpose()
    }

    /// Direção galáctica (l, b em graus; l = 0 aponta do Sol para o centro, +X).
    pub fn gal_dir(l: f64, b: f64) -> DVec3 {
        let (l, b) = (l.to_radians(), b.to_radians());
        DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin())
    }

    pub fn sky_frame(cam: DVec3, view: Mat3, fov_deg: f32, m_white: f64, m_lim: f32, dust: bool, unresolved: bool) -> FrameParams {
        let exposure = photometry::exposure_scale(m_white) as f32;
        FrameParams {
            view_now: view,
            view_open: view,
            fov_y: fov_deg.to_radians(),
            exposure_scale: exposure,
            camera_pos: cam,
            m_lim,
            e_cut_v: cut_energy_v(exposure, m_lim),
            dust,
            unresolved,
            unresolved_step_scale: 0.5,
            dither: false,
            ..FrameParams::default()
        }
    }

    pub struct Env {
        pub galaxy: Galaxy,
        pub table: Vec<[f32; 4]>,
        pub lut: [[f32; 4]; 256],
    }

    pub fn env() -> Env {
        let t0 = Instant::now();
        let galaxy = Galaxy::new(Vec::new(), f64::NEG_INFINITY);
        let lut = sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K);
        let table = galaxy.faint_rgb_table(&lut);
        println!("galáxia procedural construída em {:.1} s", t0.elapsed().as_secs_f64());
        Env { galaxy, table, lut }
    }

    pub fn setup(r: &mut Renderer, e: &Env) -> Result<()> {
        r.set_color_lut(&e.lut);
        r.set_unresolved_table(&e.table, sv_galaxy::FAINT_LUM_N as u32, sv_galaxy::N_POP as u32)
    }

    /// Câmeras de teste: (nome, posição).
    pub fn cameras() -> Vec<(&'static str, DVec3)> {
        let sun = sv_core::frame::SUN_POS;
        let out = DVec3::new(-0.5, -0.35, 0.79).normalize();
        vec![
            ("Sol", sun),
            ("2 kpc acima do Sol", DVec3::new(sun.x, sun.y, 2000.0)),
            ("bojo", DVec3::new(-600.0, 250.0, 90.0)),
            ("30 kpc", out * 30000.0),
            ("100 kpc", out * 100000.0),
        ]
    }

    fn pct(v: &mut [f64], p: f64) -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[((v.len() - 1) as f64 * p).round() as usize]
    }

    // ------------------------------------------------------------------------------------------
    // 1. Campo de extinção × optical_depth_av (CPU)
    // ------------------------------------------------------------------------------------------

    /// Pontos de teste (relativos à câmera) para uma câmera.
    fn field_points(name: &str, cam: DVec3) -> Vec<(String, DVec3)> {
        let mut pts = Vec::new();
        let mut rng = Rng::new(99);
        let dists = [30.0, 100.0, 300.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];
        let inside = |p: DVec3| p.abs().max_element() < 32700.0;
        let add_dir = |tag: &str, d: DVec3, pts: &mut Vec<(String, DVec3)>| {
            for &s in &dists {
                if inside(cam + d * s) {
                    pts.push((format!("{tag} s={s}"), d * s));
                }
            }
        };
        if name == "Sol" {
            add_dir("centro", gal_dir(0.0, 0.0), &mut pts);
            add_dir("Baade", gal_dir(1.02, -3.92), &mut pts);
            add_dir("polo", gal_dir(0.0, 90.0), &mut pts);
            add_dir("anticentro", gal_dir(180.0, 0.0), &mut pts);
            // Nuvens escuras (centros do model.rs): 0.5×, 1×, 1.5×, 2×, 4× a distância.
            for k in 0..sv_galaxy::model::N_CLOUDS {
                let rel = cloud_center(k) - cam;
                for f in [0.5, 1.0, 1.5, 2.0, 4.0] {
                    pts.push((format!("nuvem {k} ×{f}"), rel * f));
                }
            }
        }
        // Direções aleatórias: metade no céu todo, metade a |b| < 6° (onde está a poeira).
        for i in 0..96 {
            let z = if i % 2 == 0 { rng.range(-1.0, 1.0) } else { rng.range(-0.1, 0.1) };
            let phi = rng.range(0.0, std::f64::consts::TAU);
            let r = (1.0 - z * z).sqrt();
            add_dir("aleatória", DVec3::new(r * phi.cos(), r * phi.sin(), z), &mut pts);
        }
        // Pontos aleatórios DENTRO da camada de poeira (estrelas do disco vistas de qualquer lugar).
        for _ in 0..400 {
            let rr = 15000.0 * rng.f().sqrt();
            let phi = rng.range(0.0, std::f64::consts::TAU);
            let p = DVec3::new(rr * phi.cos(), rr * phi.sin(), rng.normal() * 120.0);
            if (p - cam).length() > 10.0 {
                pts.push(("disco".to_string(), p - cam));
            }
        }
        pts
    }

    /// A_V exata (Simpson, passo ≤ 2 pc) da câmera até `cam + rel`, só dentro do cubo raiz.
    pub fn fine_av(cam: DVec3, rel: DVec3) -> f64 {
        let len = rel.length();
        let Some((s0, s1)) = sv_galaxy::ray_root_span(cam, rel / len) else { return 0.0 };
        let (s0, s1) = (s0.max(0.0), s1.min(len));
        if s1 <= s0 {
            return 0.0;
        }
        let d = rel / len;
        let n = (((s1 - s0) / 2.0).ceil() as usize).max(8).next_multiple_of(2);
        let h = (s1 - s0) / n as f64;
        let f = |s: f64| sv_galaxy::dust_av_per_pc(cam + d * s);
        let mut sum = f(s0) + f(s1);
        for i in 1..n {
            sum += if i & 1 == 1 { 4.0 } else { 2.0 } * f(s0 + h * i as f64);
        }
        sum * h / 3.0
    }

    pub fn cloud_center(k: usize) -> DVec3 {
        let c = &sv_galaxy::model::model().clouds[k];
        c.center
    }

    struct FieldErr {
        bins: Vec<(String, Vec<f64>, Vec<f64>)>, // (faixa, |ΔA|, |ΔT/T|)
        worst: (f64, String),
    }

    fn field_errors(gpu: &[f32], cpu: &[f64], tags: &[(String, DVec3)]) -> FieldErr {
        let edges = [(0.0, 0.1, "A<0.1"), (0.1, 1.0, "0.1–1"), (1.0, 3.0, "1–3"), (3.0, 10.0, "3–10"), (10.0, 1e9, ">10")];
        let mut bins: Vec<(String, Vec<f64>, Vec<f64>)> = edges.iter().map(|e| (e.2.to_string(), Vec::new(), Vec::new())).collect();
        let mut worst = (0.0, String::new());
        for i in 0..cpu.len() {
            let (a, g) = (cpu[i], gpu[i] as f64);
            let da = (g - a).abs();
            let dt = (10f64.powf(-0.4 * (g - a)) - 1.0).abs();
            let b = edges.iter().position(|e| a >= e.0 && a < e.1).unwrap_or(4);
            bins[b].1.push(da);
            bins[b].2.push(dt);
            if a < 3.0 && dt > worst.0 {
                worst = (dt, format!("{} (A_cpu {:.3}, A_gpu {:.3})", tags[i].0, a, g));
            }
        }
        FieldErr { bins, worst }
    }

    pub fn field_test(video: &sdl3::VideoSubsystem, e: &Env) -> Result<i32> {
        let cfg = RendererConfig { vsync: false, star_capacity: 1 << 16, validation: true, width: 640, height: 360, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render sky field", 640, 360, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, e)?;
        let configs: Vec<(u32, u32, u32)> = std::env::var("SV_FIELD_CFGS")
            .ok()
            .map(|s| s.split(',').map(|c| {
                let v: Vec<u32> = c.split('x').map(|x| x.parse().unwrap()).collect();
                (v[0], v[1], v.get(2).copied().unwrap_or(2))
            }).collect())
            .unwrap_or(vec![(256, 96, 1), (256, 128, 1), (384, 96, 1), (384, 128, 1), (512, 128, 1), (512, 256, 1), (512, 128, 4)]);
        println!();
        println!("CAMPO DE EXTINÇÃO × optical_depth_av (CPU). Erro na transmissão |ΔT/T| = |10^(−0.4ΔA) − 1| (o que muda a energia da estrela).");
        let mut fail = 0;
        for (name, cam) in cameras() {
            let pts = field_points(name, cam);
            let t0 = Instant::now();
            // Referência: Simpson com passo ≤ 2 pc (o `optical_depth_av` usa ≤ 16 pc e erra ~0.07 mag
            // atrás da nuvem de Ofiúco, σ = 4.5 pc).
            let cpu: Vec<f64> = par_map(&pts, |(_, rel)| fine_av(cam, *rel));
            println!("\n[{name}] {} pontos (CPU {:.1} s)", pts.len(), t0.elapsed().as_secs_f64());
            println!("  {:<14} {:>9} | {:>28} | {:>40}", "N×K×sub", "montagem", "|ΔA| p50 / p95 / máx por faixa de A", "|ΔT/T| p95 (A<0.1, 0.1–1, 1–3, 3–10)");
            for &(n, k, sub) in &configs {
                let mut t = r.tuning();
                t.ext_field_res = n;
                t.ext_field_slices = k;
                t.ext_field_substeps = sub;
                r.set_tuning(t);
                let fp = sky_frame(cam, Mat3::IDENTITY, 60.0, 3.0, 12.0, true, false);
                for _ in 0..3 {
                    r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                }
                let ms = r.stats().gpu_ext_field_ms;
                let rel: Vec<Vec3> = pts.iter().map(|p| p.1.as_vec3()).collect();
                let gpu = r.probe_extinction(cam, &rel)?;
                let mut fe = field_errors(&gpu, &cpu, &pts);
                let mut s1 = String::new();
                let mut s2 = String::new();
                for (label, da, dt) in fe.bins.iter_mut() {
                    if da.is_empty() {
                        continue;
                    }
                    s1 += &format!("{label}:{:.3}/{:.3}/{:.2}({}) ", pct(da, 0.5), pct(da, 0.95), pct(da, 1.0), da.len());
                    if label != ">10" {
                        s2 += &format!("{:.2}% ", pct(dt, 0.95) * 100.0);
                    }
                }
                println!("  {:<14} {:>7.2}ms | {s1}| {s2}", format!("{n}×{k}×{sub}"), ms);
                println!("  {:<14} {:>9} | pior |ΔT/T| com A<3: {:.2}% em {}", "", "", fe.worst.0 * 100.0, fe.worst.1);
                // Por grupo (só pontos com A_cpu < 3, onde a estrela ainda aparece): |ΔT/T| p50/p95/máx.
                let mut groups: Vec<(String, Vec<f64>)> = Vec::new();
                for (i, (tag, rel)) in pts.iter().enumerate() {
                    if cpu[i] >= 3.0 {
                        continue;
                    }
                    let base = tag.split([' ']).next().unwrap_or("");
                    let g = if base == "disco" || base == "aleatória" {
                        let d = rel.length();
                        let b = if d < 1000.0 { "<1k" } else if d < 3000.0 { "1–3k" } else if d < 10000.0 { "3–10k" } else { ">10k" };
                        format!("{base}{b}")
                    } else {
                        base.to_string()
                    };
                    let dt = (10f64.powf(-0.4 * (gpu[i] as f64 - cpu[i])) - 1.0).abs();
                    match groups.iter_mut().find(|x| x.0 == g) {
                        Some(x) => x.1.push(dt),
                        None => groups.push((g, vec![dt])),
                    }
                }
                let mut s3 = String::new();
                for (g, v) in groups.iter_mut() {
                    s3 += &format!("{g}({}):{:.1}/{:.1}/{:.0} ", v.len(), pct(v, 0.5) * 100.0, pct(v, 0.95) * 100.0, pct(v, 1.0) * 100.0);
                }
                println!("  {:<14} {:>9} | por grupo, A<3, |ΔT/T| % p50/p95/máx: {s3}", "", "");
                if env_f64("SV_FIELD_VERBOSE", 0.0) != 0.0 {
                    for (i, (tag, rel)) in pts.iter().enumerate() {
                        if !tag.starts_with("aleat") && !tag.starts_with("disco") {
                            let s = rel.length();
                            println!("      {tag:<24} A_ref {:7.3} A_gpu {:7.3}   (optical_depth_av {:7.3})", cpu[i], gpu[i], sv_galaxy::optical_depth_av(cam, *rel / s, s));
                        }
                    }
                }
            }
        }
        let d = sv_render::Tuning::default();
        let mut t = r.tuning();
        t.ext_field_res = d.ext_field_res;
        t.ext_field_slices = d.ext_field_slices;
        t.ext_field_substeps = d.ext_field_substeps;
        r.set_tuning(t);
        fail += report_validation(r);
        Ok(fail)
    }

    // ------------------------------------------------------------------------------------------
    // 2. Estrelas com extinção: energia por canal e corte em m_lim
    // ------------------------------------------------------------------------------------------

    /// Desenha uma estrela isolada (posição relativa à câmera `rel`) e devolve a soma RGB do alvo HDR.
    fn render_star(r: &mut Renderer, fp: &FrameParams, rel: DVec3, lum: f32, teff: f32) -> Result<([f64; 3], GpuStar)> {
        let origin = rel.round();
        let star = GpuStar::new((rel - origin).as_vec3().to_array(), lum, teff);
        let range = r.alloc_stars(&[star])?;
        let d = rel.length();
        let draw = StarDraw {
            first: range.first,
            count: 1,
            bright_count: 1,
            min_dist: (d * 0.999) as f32,
            offset_now: origin.as_vec3(),
            offset_open: origin.as_vec3(),
            near_radius: 0.0,
        };
        let mut fp = *fp;
        fp.view_now = skytest::look_at(rel);
        fp.view_open = fp.view_now;
        r.request_hdr_readback();
        r.render(&fp, &[draw], &[], Vec3::ZERO, None)?;
        r.free_stars(range);
        let img = r.take_hdr_readback().context("sem readback HDR")?;
        let mut s = [0f64; 3];
        for p in img.data.chunks_exact(4) {
            for c in 0..3 {
                s[c] += p[c] as f64;
            }
        }
        Ok((s, star))
    }

    pub fn star_test(video: &sdl3::VideoSubsystem, e: &Env) -> Result<i32> {
        let cfg = RendererConfig { vsync: false, star_capacity: 1 << 16, validation: true, width: 512, height: 512, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render sky stars", 512, 512, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, e)?;
        let sun = sv_core::frame::SUN_POS;
        let k_rgb = sv_galaxy::EXT_K_RGB;
        let m_lim = 14.0f32;
        let mut cases: Vec<(&str, DVec3, DVec3)> = vec![
            ("Baade 8 kpc", sun, gal_dir(1.02, -3.92) * 8000.0),
            ("Baade 4 kpc", sun, gal_dir(1.02, -3.92) * 4000.0),
            ("centro 1 kpc", sun, gal_dir(0.0, 0.0) * 1000.0),
            ("centro 3 kpc", sun, gal_dir(0.0, 0.0) * 3000.0),
            ("l=30 b=2 4 kpc", sun, gal_dir(30.0, 2.0) * 4000.0),
            ("anticentro 2 kpc", sun, gal_dir(180.0, 0.0) * 2000.0),
            ("polo 1 kpc", sun, gal_dir(0.0, 90.0) * 1000.0),
            ("disco visto de 2 kpc acima", DVec3::new(sun.x, sun.y, 2000.0), DVec3::new(-7000.0, 1500.0, 30.0) - DVec3::new(sun.x, sun.y, 2000.0)),
            ("disco visto de 30 kpc", cameras()[3].1, DVec3::new(-3000.0, -4000.0, -40.0) - cameras()[3].1),
        ];
        for k in 0..sv_galaxy::model::N_CLOUDS {
            let c = cloud_center(k);
            cases.push((["nuvem 0 ×2", "nuvem 1 ×2", "nuvem 2 ×2", "nuvem 3 ×2"][k], sun, (c - sun) * 2.0));
        }
        println!();
        println!("ESTRELAS COM EXTINÇÃO: energia por canal desenhada × esperada (lum·k/d²·cor·10^(−0.4·A·k_c)), estrela isolada, m_lim = {m_lim}");
        println!("{:<28} {:>8} {:>8} | {:>26} | {:>26}", "caso", "A_cpu", "A_gpu", "erro R/G/B vs A_cpu (CPU)", "erro R/G/B vs A_gpu (campo)");
        let mut worst_cpu = 0f64;
        let mut worst_gpu = 0f64;
        let mut fail = 0;
        for &(name, cam, rel) in &cases {
            let s = rel.length();
            let a_cpu = fine_av(cam, rel);
            let fp = sky_frame(cam, Mat3::IDENTITY, 30.0, 3.0, m_lim, true, false);
            // Monta o campo para esta câmera (montagem urgente no 1º quadro).
            r.render(&fp, &[], &[], Vec3::ZERO, None)?;
            let a_gpu = r.probe_extinction(cam, &[rel.as_vec3()])?[0] as f64;
            for &teff in &[5772.0f32, 3000.0, 25000.0] {
                // Energia V sem extinção ~ 0.5 (não satura muito).
                let lum = (0.5 * 4.0 * std::f64::consts::PI * s * s / fp.exposure_scale as f64 * 10f64.powf(0.4 * a_cpu.min(12.0))) as f32;
                let (sum, star) = render_star(r, &fp, rel, lum, teff)?;
                let col = lut_color(&e.lut, star.packed);
                let ev = star.lum_v() as f64 * fp.exposure_scale as f64 / (4.0 * std::f64::consts::PI * s * s);
                let mut e1 = [0f64; 3];
                let mut e2 = [0f64; 3];
                for c in 0..3 {
                    let exp_cpu = ev * col[c] * 10f64.powf(-0.4 * a_cpu * k_rgb[c]);
                    let exp_gpu = ev * col[c] * 10f64.powf(-0.4 * a_gpu * k_rgb[c]);
                    e1[c] = sum[c] / exp_cpu - 1.0;
                    e2[c] = sum[c] / exp_gpu - 1.0;
                }
                let m1 = e1.iter().fold(0f64, |m, v| m.max(v.abs()));
                let m2 = e2.iter().fold(0f64, |m, v| m.max(v.abs()));
                worst_cpu = worst_cpu.max(m1);
                worst_gpu = worst_gpu.max(m2);
                println!(
                    "{:<28} {:>8.3} {:>8.3} | {:>+7.2}% {:>+7.2}% {:>+7.2}% | {:>+7.2}% {:>+7.2}% {:>+7.2}%   T={teff}",
                    name,
                    a_cpu,
                    a_gpu,
                    e1[0] * 100.0,
                    e1[1] * 100.0,
                    e1[2] * 100.0,
                    e2[0] * 100.0,
                    e2[1] * 100.0,
                    e2[2] * 100.0
                );
            }
        }
        let ok = worst_cpu <= 0.02 && worst_gpu <= 2e-3;
        println!(
            "pior |erro| por canal: {:.2}% contra a A_V exata da CPU (limite 2%), {:.3}% contra a A_V do próprio campo  {}",
            worst_cpu * 100.0,
            worst_gpu * 100.0,
            if ok { "ok" } else { "FALHOU" }
        );
        fail += !ok as i32;

        // Corte exatamente em m_lim: estrelas logo acima/abaixo (margem δ em magnitude extinta,
        // pela A_V que o shader usa = sonda do campo), com e sem poeira.
        println!();
        println!("CORTE EM m_lim = {m_lim}: estrela desenhada sse V extinta ≤ m_lim (δ = m_lim − V_extinta)");
        let mut cut_fail = 0;
        let mut n_cut = 0;
        for &(name, cam, rel) in cases.iter().take(8) {
            for dust in [false, true] {
                let fp = sky_frame(cam, Mat3::IDENTITY, 30.0, 3.0, m_lim, dust, false);
                r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                let a = if dust { r.probe_extinction(cam, &[rel.as_vec3()])?[0] as f64 } else { 0.0 };
                if a > 8.0 {
                    continue;
                }
                let s = rel.length();
                let mut line = format!("{:<28} {:<10}", name, if dust { format!("A={a:.3}") } else { "sem poeira".into() });
                for &delta in &[0.003f64, -0.003, 0.02, -0.02, 0.5, -0.5] {
                    // V extinta = m_lim − δ.
                    let m_app = m_lim as f64 - delta - a;
                    let lum = (photometry::irradiance_from_apparent_mag(m_app) * 4.0 * std::f64::consts::PI * s * s) as f32;
                    let (sum, star) = render_star(r, &fp, rel, lum, 5772.0)?;
                    // Margem real depois da quantização do código de luminosidade.
                    let ev = star.lum_v() as f64 * fp.exposure_scale as f64 / (4.0 * std::f64::consts::PI * s * s);
                    let margin = 2.5 * (ev * 10f64.powf(-0.4 * a) / fp.e_cut_v as f64).log10();
                    let drawn = sum[0] + sum[1] + sum[2] > 0.0;
                    let want = margin >= 0.0;
                    let good = drawn == want;
                    n_cut += 1;
                    cut_fail += !good as i32;
                    line += &format!("  δ={delta:+.3}:{}{}", if drawn { "sim" } else { "não" }, if good { "" } else { "(ERRO)" });
                }
                println!("{line}");
            }
        }
        println!("{n_cut} estrelas no corte, {cut_fail} erradas  {}", if cut_fail == 0 { "ok" } else { "FALHOU" });
        fail += (cut_fail > 0) as i32;
        fail += report_validation(r);
        Ok(fail)
    }

    // ------------------------------------------------------------------------------------------
    // 3. Luz não resolvida: GPU × Galaxy::unresolved_radiance (CPU)
    // ------------------------------------------------------------------------------------------

    /// Ângulo sólido exato de um pixel retilíneo [x0, x1]×[y0, y1] (px a partir do centro óptico).
    fn pixel_omega(x0: f64, x1: f64, y0: f64, y1: f64, f: f64) -> f64 {
        let g = |x: f64, y: f64| (x * y / (f * (x * x + y * y + f * f).sqrt())).atan();
        g(x1, y1) - g(x0, y1) - g(x1, y0) + g(x0, y0)
    }

    /// Vistas (rotação, fov) para uma câmera: de dentro, 6 direções (céu todo); de fora, o centro.
    fn views(cam: DVec3) -> Vec<(Mat3, f32)> {
        if cam.length() > 20000.0 {
            let fov = (2.0 * (24000.0 / cam.length()).atan()).to_degrees() as f32;
            vec![(look_at(-cam), fov)]
        } else {
            // Eixos girados (não alinhados às faces do cubemap).
            let rot = glam::DQuat::from_euler(glam::EulerRot::ZXY, 0.37, 0.21, 0.11);
            [DVec3::X, -DVec3::X, DVec3::Y, -DVec3::Y, DVec3::Z, -DVec3::Z].iter().map(|&d| (look_at(rot * d), 75.0)).collect()
        }
    }

    pub struct UnresStats {
        pub n: usize,
        pub p50: f64,
        pub p95: f64,
        pub max: f64,
        pub bias: f64,
        pub sum_ratio: f64,
    }

    /// Compara os pixels amostrados de uma leitura HDR com a referência.
    fn compare(samples: &[(usize, [f64; 3])], img: &HdrImage) -> UnresStats {
        let lum = |c: &[f64; 3]| c[0] + c[1] + c[2];
        let ref_max = samples.iter().map(|s| lum(&s.1)).fold(0.0, f64::max);
        let mut errs = Vec::new();
        let (mut sg, mut sc, mut bias) = (0.0, 0.0, 0.0);
        for (idx, c) in samples {
            let g = &img.data[idx * 4..idx * 4 + 3];
            let gl = g[0] as f64 + g[1] as f64 + g[2] as f64;
            let cl = lum(c);
            if cl < 1e-4 * ref_max || cl <= 0.0 {
                continue;
            }
            let e = gl / cl - 1.0;
            errs.push(e.abs());
            bias += e;
            sg += gl;
            sc += cl;
        }
        let n = errs.len();
        UnresStats { n, p50: pct(&mut errs, 0.5), p95: pct(&mut errs, 0.95), max: pct(&mut errs, 1.0), bias: bias / n.max(1) as f64, sum_ratio: sg / sc - 1.0 }
    }

    pub fn unresolved_test(video: &sdl3::VideoSubsystem, e: &Env) -> Result<i32> {
        let cfg = RendererConfig { vsync: false, star_capacity: 1 << 16, validation: true, width: W, height: H, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render sky unresolved", W, H, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, e)?;
        let (w, h) = r.extent();
        let m_lim = env_f64("SV_UNRES_MLIM", 12.0) as f32;
        let m_white = 3.0;
        let accum = r.tuning().unresolved_accum_max;
        let mut t = r.tuning();
        t.sky_update_frames = 1;
        t.unresolved_res = env_f64("SV_UNRES_F", t.unresolved_res as f64) as u32;
        r.set_tuning(t);
        let step = env_f64("SV_UNRES_STEP", 0.5) as f32;
        println!();
        println!(
            "LUZ NÃO RESOLVIDA: pixel do alvo HDR × Galaxy::unresolved_radiance · exposure · Ω_pixel (exato), m_lim = {m_lim}, step_scale {step}, cubemap {}²×6",
            t.unresolved_res
        );
        println!("erro relativo em R+G+B por pixel (16×9 pixels por vista; ignora pixels < 1e-4 do máximo da referência)");
        println!("{:<20} {:<7} {:<26} {:>5} {:>8} {:>8} {:>8} {:>9} {:>9}", "câmera", "poeira", "montagens", "n", "p50", "p95", "máx", "viés méd", "Σgpu/Σcpu");
        let mut fail = 0;
        for dust in [false, true] {
            for (name, cam) in cameras() {
                let vs = views(cam);
                // Referência: pixels de cada vista.
                let mut jobs = Vec::new();
                for (vi, (view, fov)) in vs.iter().enumerate() {
                    let f = 0.5 * h as f64 / (0.5 * (*fov as f64).to_radians()).tan();
                    let inv = view.transpose().as_dmat3();
                    for j in 0..9 {
                        for i in 0..16 {
                            let px = ((i as f64 + 0.5) * w as f64 / 16.0) as u32;
                            let py = ((j as f64 + 0.5) * h as f64 / 9.0) as u32;
                            let (x0, y0) = (px as f64 - 0.5 * w as f64, 0.5 * h as f64 - py as f64 - 1.0);
                            let dcam = DVec3::new(x0 + 0.5, y0 + 0.5, -f).normalize();
                            let omega = pixel_omega(x0, x0 + 1.0, y0, y0 + 1.0, f);
                            jobs.push((vi, (py * w + px) as usize, inv * dcam, omega));
                        }
                    }
                }
                let exposure = photometry::exposure_scale(m_white);
                let t0 = Instant::now();
                let refs: Vec<[f64; 3]> = par_map(&jobs, |(_, _, dir, omega)| {
                    let l = e.galaxy.unresolved_radiance(cam, *dir, m_lim as f64, dust, &e.table);
                    l.map(|v| v * exposure * omega)
                });
                let cpu_s = t0.elapsed().as_secs_f64();
                for (label, acc) in [("1", 1u32), ("acumulado", accum)] {
                    let mut t = r.tuning();
                    t.unresolved_accum_max = acc;
                    r.set_tuning(t);
                    let mut all_samples: Vec<(usize, [f64; 3])> = Vec::new();
                    let mut all_gpu: Vec<f32> = Vec::new();
                    let mut n_acc = 0;
                    let mut f_now = 0;
                    for (vi, (view, fov)) in vs.iter().enumerate() {
                        let fp = FrameParams { unresolved_step_scale: step, ..sky_frame(cam, *view, *fov, m_white, m_lim, dust, true) };
                        // Converge: até `acc` montagens acumuladas (o orçamento por quadro pode
                        // espalhar cada montagem por vários quadros).
                        let mut guard = 0;
                        loop {
                            r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                            guard += 1;
                            if guard >= acc + 2 && r.stats().unresolved_accum >= acc && r.stats().unresolved_res_now > 0 {
                                break;
                            }
                            if guard > 20000 {
                                bail!("luz não resolvida não convergiu");
                            }
                        }
                        r.request_hdr_readback();
                        r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                        n_acc = r.stats().unresolved_accum;
                        f_now = r.stats().unresolved_res_now;
                        let img = r.take_hdr_readback().context("sem readback HDR")?;
                        // Junta as vistas numa lista só (índices deslocados).
                        let base = all_gpu.len() / 4;
                        all_gpu.extend_from_slice(&img.data);
                        for (k, job) in jobs.iter().enumerate() {
                            if job.0 == vi {
                                all_samples.push((base + job.1, refs[k]));
                            }
                        }
                    }
                    let img = HdrImage { width: w, height: h * vs.len() as u32, data: all_gpu };
                    let s = compare(&all_samples, &img);
                    let ok = s.p95 <= 0.03 && s.bias.abs() <= 0.01 && s.sum_ratio.abs() <= 0.01;
                    if label != "1" && !ok {
                        fail += 1;
                    }
                    println!(
                        "{:<20} {:<7} {:<26} {:>5} {:>7.2}% {:>7.2}% {:>7.2}% {:>+8.2}% {:>+8.2}%  {}{}",
                        name,
                        if dust { "sim" } else { "não" },
                        format!("{label} (n={n_acc}, F={f_now})"),
                        s.n,
                        s.p50 * 100.0,
                        s.p95 * 100.0,
                        s.max * 100.0,
                        s.bias * 100.0,
                        s.sum_ratio * 100.0,
                        if ok { "ok" } else if label == "1" { "-" } else { "FALHOU" },
                        if label == "1" { format!("  (CPU {cpu_s:.1} s)") } else { String::new() }
                    );
                }
            }
        }
        let mut t = r.tuning();
        t.unresolved_accum_max = accum;
        t.sky_update_frames = sv_render::Tuning::default().sky_update_frames;
        r.set_tuning(t);
        fail += report_validation(r);
        Ok(fail)
    }

    // ------------------------------------------------------------------------------------------
    // 4. Conservação de ponta a ponta com estrelas reais do sv-galaxy
    // ------------------------------------------------------------------------------------------

    pub struct Loaded {
        pub draws_src: Vec<(DVec3, f64, StarRange, Vec<f32>)>, // centro do nó, meia aresta, range, lums
        pub n_stars: u64,
        pub m_lim_eff: f64,
    }

    /// Carrega no renderer os chunks da seleção que podem cair no campo de visão.
    pub fn load(r: &mut Renderer, g: &Galaxy, cam: DVec3, view: &Mat3, fov_deg: f32, aspect: f32, m_lim: f64, budget: f64) -> Result<Loaded> {
        let t0 = Instant::now();
        let sel = g.select_chunks(cam, m_lim, budget, 3.0);
        let vd = view.as_dmat3();
        let tan_y = (0.5 * (fov_deg as f64).to_radians()).tan() * 1.15 + 0.02;
        let tan_x = tan_y * aspect as f64;
        let keys: Vec<ChunkKey> = sel
            .chunks
            .iter()
            .copied()
            .filter(|k| {
                let c = k.node.center() - cam;
                let rad = k.node.half_size() * 1.7321;
                let pc = vd * c;
                let depth = -pc.z;
                let nx = (1.0 + tan_x * tan_x).sqrt();
                let ny = (1.0 + tan_y * tan_y).sqrt();
                !(depth < -rad || (pc.x.abs() - depth * tan_x) / nx > rad || (pc.y.abs() - depth * tan_y) / ny > rad)
            })
            .collect();
        let chunks = par_map(&keys, |k| {
            let stars = g.generate_chunk(*k);
            let c = k.node.center();
            let gpu: Vec<GpuStar> = stars.iter().map(|s| s.to_gpu(c)).collect();
            (c, k.node.half_size(), gpu)
        });
        let mut out = Loaded { draws_src: Vec::new(), n_stars: 0, m_lim_eff: sel.m_lim_eff };
        for (c, half, gpu) in chunks {
            if gpu.is_empty() {
                continue;
            }
            let range = r.alloc_stars(&gpu)?;
            out.n_stars += gpu.len() as u64;
            out.draws_src.push((c, half, range, gpu.iter().map(|s| s.lum_v()).collect()));
        }
        println!(
            "    seleção m_lim {m_lim} (efetivo {:.2}): {} chunks, {} no campo, {:.2} M estrelas carregadas em {:.1} s",
            sel.m_lim_eff,
            sel.chunks.len(),
            keys.len(),
            out.n_stars as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );
        Ok(out)
    }

    pub fn free(r: &mut Renderer, l: Loaded) {
        for (_, _, range, _) in l.draws_src {
            r.free_stars(range);
        }
    }

    /// Draws do quadro (cortes por prefixo como no app).
    pub fn draws(r: &Renderer, l: &Loaded, fp: &FrameParams) -> Vec<StarDraw> {
        let k = fp.exposure_scale as f64 / (4.0 * std::f64::consts::PI);
        let bright = r.bright_energy_threshold(fp) as f64;
        let cam = fp.camera_pos;
        let mut v = Vec::new();
        for (c, half, range, lums) in &l.draws_src {
            let rel = *c - cam;
            let min_dist = (rel.abs() - DVec3::splat(*half)).max(DVec3::ZERO).length();
            let md2 = (min_dist * min_dist).max(1e-30);
            let lum_min = fp.e_cut_v as f64 * md2 / k;
            let count = lums.partition_point(|&x| x as f64 >= lum_min * 0.98) as u32;
            if count == 0 {
                continue;
            }
            let lum_bright = bright * md2 / k;
            let bright_count = lums.partition_point(|&x| x as f64 >= lum_bright) as u32;
            v.push(StarDraw {
                first: range.first,
                count,
                bright_count,
                min_dist: min_dist as f32,
                offset_now: rel.as_vec3(),
                offset_open: rel.as_vec3(),
                near_radius: 0.0,
            });
        }
        v
    }

    fn hdr_sum(img: &HdrImage) -> [f64; 3] {
        let mut s = [0f64; 3];
        for p in img.data.chunks_exact(4) {
            for c in 0..3 {
                s[c] += p[c] as f64;
            }
        }
        s
    }

    /// Renderiza até a luz não resolvida convergir e lê o alvo HDR.
    pub fn converge(r: &mut Renderer, fp: &FrameParams, draws: &[StarDraw]) -> Result<HdrImage> {
        let mut guard = 0;
        loop {
            r.render(fp, draws, &[], Vec3::ZERO, None)?;
            guard += 1;
            let s = r.stats();
            let acc_ok = !fp.unresolved || s.unresolved_accum >= r.tuning().unresolved_accum_max;
            if s.pending_upload_stars == 0 && s.skipped_draws == 0 && acc_ok && guard >= 4 {
                break;
            }
            if guard > 4000 {
                bail!("não convergiu");
            }
        }
        r.request_hdr_readback();
        r.render(fp, draws, &[], Vec3::ZERO, None)?;
        r.take_hdr_readback().context("sem readback HDR")
    }

    pub fn conservation_test(video: &sdl3::VideoSubsystem, e: &Env) -> Result<i32> {
        let cfg = RendererConfig { vsync: false, star_capacity: 48 << 20, validation: true, width: W, height: H, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render sky conservation", W, H, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, e)?;
        let mut t = r.tuning();
        t.sky_update_frames = 1;
        r.set_tuning(t);
        let (w, h) = r.extent();
        let aspect = w as f32 / h as f32;
        let sun = sv_core::frame::SUN_POS;
        let cams = [("Sol → centro", sun, look_at(DVec3::X), 60.0f32), ("30 kpc", cameras()[3].1, look_at(-cameras()[3].1), 75.0)];
        println!();
        println!("CONSERVAÇÃO: energia total do alvo HDR (estrelas reais do sv-galaxy + luz não resolvida) para m_lim = 6, 9, 12");
        println!("{:<14} {:<7} {:>6} {:>9} {:>14} {:>14} {:>14} {:>9}", "câmera", "poeira", "m_lim", "estrelas", "Σ estrelas", "Σ não resolv.", "Σ total (G)", "Δ vs m=6");
        let mut fail = 0;
        for &(name, cam, view, fov) in &cams {
            for dust in [false, true] {
                let mut totals = Vec::new();
                for &m_lim in &[6.0f64, 9.0, 12.0] {
                    let loaded = load(r, &e.galaxy, cam, &view, fov, aspect, m_lim, 40e6)?;
                    let m_eff = loaded.m_lim_eff.min(m_lim) as f32;
                    let fp = sky_frame(cam, view, fov, 3.0, m_eff, dust, true);
                    let dr = draws(r, &loaded, &fp);
                    let all = hdr_sum(&converge(r, &fp, &dr)?);
                    let fp_s = FrameParams { unresolved: false, ..fp };
                    let stars = hdr_sum(&converge(r, &fp_s, &dr)?);
                    let ns = r.stats().point_stars + r.stats().quad_stars;
                    free(r, loaded);
                    for _ in 0..3 {
                        r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                    }
                    let d = if let Some(t0) = totals.first() { all[1] / t0 - 1.0 } else { 0.0 };
                    totals.push(all[1]);
                    println!(
                        "{:<14} {:<7} {:>6.2} {:>9} {:>14.5e} {:>14.5e} {:>14.5e} {:>+8.2}%   (R {:.4e} B {:.4e})",
                        name,
                        if dust { "sim" } else { "não" },
                        m_eff,
                        ns,
                        stars[1],
                        all[1] - stars[1],
                        all[1],
                        d * 100.0,
                        all[0],
                        all[2]
                    );
                }
                let (lo, hi) = totals.iter().fold((f64::INFINITY, 0f64), |(a, b), &v| (a.min(v), b.max(v)));
                let ok = hi / lo - 1.0 <= 0.03;
                println!("{:<14} {:<7} variação máx/mín − 1 = {:.2}%  {}", name, if dust { "sim" } else { "não" }, (hi / lo - 1.0) * 100.0, if ok { "ok" } else { "FALHOU" });
                fail += !ok as i32;
            }
        }
        fail += report_validation(r);
        Ok(fail)
    }

    // ------------------------------------------------------------------------------------------
    // 5. Screenshots com estrelas reais + luz não resolvida + poeira
    // ------------------------------------------------------------------------------------------

    /// Corte de energia do app (e_min = 2e-4) → m_lim para a exposição.
    pub fn app_m_lim(m_white: f64) -> f64 {
        m_lim_for(photometry::exposure_scale(m_white) as f32, 2e-4) as f64
    }

    #[allow(clippy::too_many_arguments)]
    fn shot(r: &mut Renderer, e: &Env, cam: DVec3, view: Mat3, fov: f32, m_white: f64, dust: bool, path: &std::path::Path) -> Result<String> {
        let (w, h) = r.extent();
        let m_lim = app_m_lim(m_white);
        let loaded = load(r, &e.galaxy, cam, &view, fov, w as f32 / h as f32, m_lim, 16e6)?;
        let m_eff = loaded.m_lim_eff.min(m_lim) as f32;
        let fp = sky_frame(cam, view, fov, m_white, m_eff, dust, env_f64("SV_SHOT_UNRES", 1.0) != 0.0);
        let fp = FrameParams { dither: true, unresolved_step_scale: env_f64("SV_SHOT_STEP", 0.5) as f32, ..fp };
        let mut dr = draws(r, &loaded, &fp);
        if env_f64("SV_SHOT_STARS", 1.0) == 0.0 {
            dr.clear();
        }
        let img = converge(r, &fp, &dr)?;
        // Diagnóstico: SV_SHOT_PROFILE="x,y0,y1" compara uma coluna de pixels com a CPU
        // (Galaxy::unresolved_radiance); faz sentido com SV_SHOT_STARS=0.
        if let Ok(spec) = std::env::var("SV_SHOT_PROFILE") {
            let p: Vec<u32> = spec.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let (px, y0, y1) = (p[0], p[1], p[2]);
            let f = 0.5 * h as f64 / (0.5 * (fov as f64).to_radians()).tan();
            let inv = view.transpose().as_dmat3();
            let exposure = photometry::exposure_scale(m_white);
            let ys: Vec<u32> = (y0..y1).collect();
            let refs: Vec<[f64; 3]> = par_map(&ys, |&py| {
                let (x0, yy) = (px as f64 - 0.5 * w as f64, 0.5 * h as f64 - py as f64 - 1.0);
                let dir = inv * DVec3::new(x0 + 0.5, yy + 0.5, -f).normalize();
                let omega = pixel_omega(x0, x0 + 1.0, yy, yy + 1.0, f);
                e.galaxy.unresolved_radiance(cam, dir, m_eff as f64, dust, &e.table).map(|v| v * exposure * omega)
            });
            println!("perfil x={px}: y, GPU (R+G+B), CPU (R+G+B), GPU/CPU-1");
            for (k, &py) in ys.iter().enumerate() {
                let i = ((py * w + px) * 4) as usize;
                let g = (img.data[i] + img.data[i + 1] + img.data[i + 2]) as f64;
                let c = refs[k][0] + refs[k][1] + refs[k][2];
                println!("{py:5} {g:12.5e} {c:12.5e} {:+8.3}%", (g / c - 1.0) * 100.0);
            }
        }
        r.request_screenshot(path.to_path_buf());
        r.render(&fp, &dr, &[], Vec3::ZERO, None)?;
        r.render(&fp, &dr, &[], Vec3::ZERO, None)?;
        let s = r.stats();
        let line = format!(
            "{}: m_white {m_white}, m_lim {:.2} (pedido {:.2}), poeira {}, {:.2} M estrelas desenhadas",
            path.file_name().unwrap().to_string_lossy(),
            m_eff,
            m_lim,
            dust,
            (s.point_stars + s.quad_stars) as f64 / 1e6
        );
        free(r, loaded);
        // Os ranges liberados só voltam depois que os quadros em voo terminam.
        for _ in 0..3 {
            r.render(&fp, &[], &[], Vec3::ZERO, None)?;
        }
        println!("{line}");
        Ok(line)
    }

    fn read_png(path: &std::path::Path) -> Result<(u32, u32, Vec<u8>)> {
        let mut reader = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?)).read_info()?;
        let mut buf = vec![0u8; reader.output_buffer_size().context("png grande demais")?];
        let info = reader.next_frame(&mut buf)?;
        buf.truncate(info.buffer_size());
        Ok((info.width, info.height, buf))
    }

    /// Mosaico 2×2 (cada imagem reduzida 2× por média em sRGB — só para inspeção).
    fn mosaic(tiles: &[PathBuf], out: &std::path::Path) -> Result<()> {
        let imgs: Vec<_> = tiles.iter().map(|p| read_png(p)).collect::<Result<_>>()?;
        let (tw, th) = (imgs[0].0 / 2, imgs[0].1 / 2);
        let (w, h) = (tw * 2, th * 2);
        let mut px = vec![0u8; (w * h * 3) as usize];
        for (k, (iw, _, data)) in imgs.iter().enumerate() {
            let (ox, oy) = ((k as u32 % 2) * tw, (k as u32 / 2) * th);
            for y in 0..th {
                for x in 0..tw {
                    for c in 0..3 {
                        let g = |dx: u32, dy: u32| data[(((2 * y + dy) * iw + 2 * x + dx) * 3 + c) as usize] as u32;
                        let v = (g(0, 0) + g(1, 0) + g(0, 1) + g(1, 1) + 2) / 4;
                        px[(((oy + y) * w + ox + x) * 3 + c) as usize] = v as u8;
                    }
                }
            }
        }
        let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(out)?), w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header()?;
        wr.write_image_data(&px)?;
        wr.finish()?;
        println!("mosaico {w}x{h} em {}", out.display());
        Ok(())
    }

    pub fn shots(video: &sdl3::VideoSubsystem, dir: PathBuf) -> Result<i32> {
        let e = env();
        std::fs::create_dir_all(&dir)?;
        let cfg = RendererConfig { vsync: false, star_capacity: 20 << 20, validation: true, width: W, height: H, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render sky shots", W, H, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, &e)?;
        let sun = sv_core::frame::SUN_POS;
        let out = DVec3::new(-0.5, -0.35, 0.79).normalize();
        let above = DVec3::new(sun.x, sun.y, 2000.0);
        let m_far = env_f64("SV_SHOT_MWHITE_FAR", 7.0);
        let only = std::env::var("SV_SHOTS").unwrap_or_default();
        let want = |n: &str| only.is_empty() || only.split(',').any(|x| n.starts_with(x));
        let mut list: Vec<(&str, DVec3, Mat3, f32, f64, bool)> = vec![
            ("sky_sun_gc_m3", sun, look_at(DVec3::X), 60.0, 3.0, true),
            ("sky_sun_gc_m7", sun, look_at(DVec3::X), 60.0, 7.0, true),
            ("sky_sun_gc_m7_nodust", sun, look_at(DVec3::X), 60.0, 7.0, false),
            ("sky_above2kpc", above, look_at(DVec3::new(0.0, 0.0, 0.0) - above), 60.0, m_far, true),
            ("sky_30kpc", out * 30000.0, look_at(-out), 60.0, m_far, true),
            ("sky_100kpc", out * 100000.0, look_at(-out), 60.0, m_far, true),
        ];
        // Sol → centro com a mesma exposição dos de longe, para o mosaico.
        if m_far != 7.0 {
            list.push(("sky_sun_gc_far", sun, look_at(DVec3::X), 60.0, m_far, true));
        }
        // Câmera avulsa para diagnóstico: SV_SHOT_CAM="x,y,z" SV_SHOT_TARGET="x,y,z"
        // SV_SHOT_FOV, SV_SHOT_MW, SV_SHOT_NAME; SV_TUNE_CUBE / SV_TUNE_FIELD forçam resoluções.
        let v3 = |s: String| -> Option<DVec3> {
            let p: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (p.len() == 3).then(|| DVec3::new(p[0], p[1], p[2]))
        };
        let custom_name = std::env::var("SV_SHOT_NAME").unwrap_or_else(|_| "sky_custom".into());
        if let Some(cam) = std::env::var("SV_SHOT_CAM").ok().and_then(v3) {
            let tgt = std::env::var("SV_SHOT_TARGET").ok().and_then(v3).unwrap_or(DVec3::ZERO);
            let fov = env_f64("SV_SHOT_FOV", 60.0) as f32;
            let mw = env_f64("SV_SHOT_MW", 10.0);
            let dust = env_f64("SV_SHOT_DUST", 1.0) != 0.0;
            list = vec![(custom_name.as_str(), cam, look_at(tgt - cam), fov, mw, dust)];
            let mut t = r.tuning();
            let cube = env_f64("SV_TUNE_CUBE", 0.0) as u32;
            if cube > 0 {
                t.unresolved_res = cube;
                t.unresolved_res_max = cube.max(t.unresolved_res_max);
            }
            let field = env_f64("SV_TUNE_FIELD", 0.0) as u32;
            if field > 0 {
                t.ext_field_res = field;
            }
            r.set_tuning(t);
        }
        let mut code = 0;
        for &(name, cam, view, fov, mw, dust) in &list {
            if want(name) {
                shot(r, &e, cam, view, fov, mw, dust, &dir.join(format!("{name}.png")))?;
            }
        }
        code |= report_validation(r);
        drop(gfx);
        let sun_tile = if m_far != 7.0 { "sky_sun_gc_far" } else { "sky_sun_gc_m7" };
        let tiles: Vec<PathBuf> = [sun_tile, "sky_above2kpc", "sky_30kpc", "sky_100kpc"].iter().map(|n| dir.join(format!("{n}.png"))).collect();
        if tiles.iter().all(|p| p.exists()) {
            mosaic(&tiles, &dir.join("sky_mosaic.png"))?;
        }
        Ok(code)
    }

    // ------------------------------------------------------------------------------------------
    // 6. Bench das passadas novas (campo, cubemap, desenho)
    // ------------------------------------------------------------------------------------------

    pub fn bench(video: &sdl3::VideoSubsystem, w: u32, h: u32, frames: u32) -> Result<i32> {
        let e = env();
        let cfg = RendererConfig { vsync: false, star_capacity: 1 << 16, validation: false, width: w, height: h, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render sky bench", w, h, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, &e)?;
        let (w, h) = r.extent();
        let sun = sv_core::frame::SUN_POS;
        let out = DVec3::new(-0.5, -0.35, 0.79).normalize();
        let t = r.tuning();
        println!();
        println!(
            "BENCH CÉU {w}x{h}: campo {}²×{} (sub {}), cubemap {}²×6, {} quadros por montagem, acumula até {}, {frames} quadros medidos",
            t.ext_field_res, t.ext_field_slices, t.ext_field_substeps, t.unresolved_res, t.sky_update_frames, t.unresolved_accum_max
        );
        println!(
            "{:<10} {:<6} {:>5} {:<22} | {:>8} {:>8} {:>8} {:>8} | {:>9} {:>8} {:>8} {:>7}",
            "câmera", "poeira", "passo", "movimento", "campo", "cubo", "desenho", "total", "idade cubo", "urg. cubo", "urg. campo", "n acum"
        );
        // (nome, posição, velocidade em pc/quadro)
        let cases: [(&str, DVec3, &[(&str, f64)]); 3] = [
            ("Sol", sun, &[("parado", 0.0), ("0.1 pc/q (6 pc/s)", 0.1), ("1 pc/q (60 pc/s)", 1.0), ("10 pc/q (600 pc/s)", 10.0), ("100 pc/q", 100.0)]),
            ("30 kpc", out * 30000.0, &[("parado", 0.0), ("30 pc/q", 30.0), ("300 pc/q", 300.0), ("3 kpc/q", 3000.0)]),
            ("100 kpc", out * 100000.0, &[("parado", 0.0), ("100 pc/q", 100.0), ("1 kpc/q", 1000.0)]),
        ];
        for (name, cam0, speeds) in cases {
            for dust in [false, true] {
                for step in [0.5f32, 1.0] {
                    if !dust && step != 0.5 {
                        continue;
                    }
                    for &(mv, v) in speeds {
                        let view = if name == "Sol" { look_at(DVec3::X) } else { look_at(-cam0) };
                        let dir = if name == "Sol" { DVec3::new(0.6, 0.8, 0.0) } else { -cam0.normalize() };
                        let mut fp = sky_frame(cam0, view, 60.0, 7.0, 14.0, dust, true);
                        fp.unresolved_step_scale = step;
                        // Aquece: monta tudo e deixa a acumulação terminar.
                        for _ in 0..(t.sky_update_frames * (t.unresolved_accum_max + 2) + 4) {
                            r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                        }
                        let mut acc = [0f64; 4];
                        let (mut age, mut ucube, mut ufield, mut nacc) = (0f64, 0u32, 0u32, 0f64);
                        let mut pos = cam0;
                        for i in 0..frames + 2 {
                            pos += dir * v;
                            fp.camera_pos = pos;
                            r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                            if i >= 2 {
                                let s = r.stats();
                                if env_f64("SV_SKYBENCH_TRACE", 0.0) != 0.0 && i < 26 {
                                    println!(
                                        "      q{i}: campo {:.3} ms ({} linhas) cubo {:.3} ms ({} linhas, F={}) urg {}/{}",
                                        s.gpu_ext_field_ms,
                                        s.ext_field_rows,
                                        s.gpu_unresolved_build_ms,
                                        s.unresolved_rows,
                                        s.unresolved_res_now,
                                        s.ext_field_urgent,
                                        s.unresolved_urgent
                                    );
                                }
                                acc[0] += s.gpu_ext_field_ms as f64;
                                acc[1] += s.gpu_unresolved_build_ms as f64;
                                acc[2] += s.gpu_unresolved_draw_ms as f64;
                                acc[3] += (s.gpu_ext_field_ms + s.gpu_unresolved_build_ms + s.gpu_unresolved_draw_ms) as f64;
                                age += s.unresolved_age_frames as f64;
                                ucube += s.unresolved_urgent as u32;
                                ufield += s.ext_field_urgent as u32;
                                nacc += s.unresolved_accum as f64;
                            }
                        }
                        let n = frames as f64;
                        println!(
                            "{:<10} {:<6} {:>5} {:<22} | {:>6.3}ms {:>6.3}ms {:>6.3}ms {:>6.3}ms | {:>8.1}q {:>9} {:>9} {:>7.1}",
                            name,
                            if dust { "sim" } else { "não" },
                            step,
                            mv,
                            acc[0] / n,
                            acc[1] / n,
                            acc[2] / n,
                            acc[3] / n,
                            age / n,
                            ucube,
                            ufield,
                            nacc / n
                        );
                    }
                }
            }
        }
        // Custo de uma montagem completa (urgente) do campo e do cubo, isolado.
        for (name, cam0) in [("Sol", sun), ("30 kpc", out * 30000.0), ("100 kpc", out * 100000.0)] {
            for dust in [false, true] {
                let fp = sky_frame(cam0, look_at(DVec3::X), 60.0, 7.0, 14.0, dust, true);
                let mut tt = r.tuning();
                tt.unresolved_accum_max = 1;
                r.set_tuning(tt);
                let mut m = [0f64; 2];
                let reps = 6;
                for k in 0..reps {
                    // Teletransporte força montagem urgente (cubo e campo inválidos).
                    let dref = (cam0.abs() - DVec3::new(20000.0, 20000.0, 300.0)).max(DVec3::ZERO).length().max(100.0);
                    let p = cam0 + DVec3::new(0.0, if k % 2 == 0 { 0.6 * dref } else { 0.0 }, 0.0);
                    let fp = FrameParams { camera_pos: p, ..fp };
                    r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                    r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                    r.render(&fp, &[], &[], Vec3::ZERO, None)?;
                    let s = r.stats(); // = quadro da montagem urgente
                    m[0] += s.gpu_ext_field_ms as f64;
                    m[1] += s.gpu_unresolved_build_ms as f64;
                }
                r.set_tuning(t);
                println!(
                    "montagem urgente completa, {name}, poeira {}: campo {:.2} ms, cubo {:.2} ms",
                    if dust { "sim" } else { "não" },
                    m[0] / reps as f64,
                    m[1] / reps as f64
                );
            }
        }
        Ok(0)
    }

    // ------------------------------------------------------------------------------------------
    // 7. Vitrine da PSF do instrumento: 3 modos × fiel/comprimida em estrelas brilhantes reais
    // ------------------------------------------------------------------------------------------

    /// Grade cols × linhas de recortes (x, y, w, h) das imagens (1×), ou das imagens inteiras
    /// reduzidas 2× (crop = None).
    fn grid(tiles: &[PathBuf], cols: usize, crop: Option<(u32, u32, u32, u32)>, out: &std::path::Path) -> Result<()> {
        let imgs: Vec<_> = tiles.iter().map(|p| read_png(p)).collect::<Result<_>>()?;
        let (iw, ih) = (imgs[0].0, imgs[0].1);
        let (tw, th) = match crop {
            Some((_, _, w, h)) => (w, h),
            None => (iw / 2, ih / 2),
        };
        let rows = tiles.len().div_ceil(cols);
        let (w, h) = (tw * cols as u32, th * rows as u32);
        let mut px = vec![0u8; (w * h * 3) as usize];
        for (k, (_, _, data)) in imgs.iter().enumerate() {
            let (ox, oy) = ((k % cols) as u32 * tw, (k / cols) as u32 * th);
            for y in 0..th {
                for x in 0..tw {
                    for c in 0..3 {
                        let v = match crop {
                            Some((cx, cy, _, _)) => {
                                let (sx, sy) = ((cx + x).min(iw - 1), (cy + y).min(ih - 1));
                                data[((sy * iw + sx) * 3 + c) as usize]
                            }
                            None => {
                                let g = |dx: u32, dy: u32| data[(((2 * y + dy) * iw + 2 * x + dx) * 3 + c) as usize] as u32;
                                ((g(0, 0) + g(1, 0) + g(0, 1) + g(1, 1) + 2) / 4) as u8
                            }
                        };
                        px[(((oy + y) * w + ox + x) * 3 + c) as usize] = v;
                    }
                }
            }
        }
        let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(out)?), w, h);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header()?;
        wr.write_image_data(&px)?;
        wr.finish()?;
        println!("grade {w}x{h} em {}", out.display());
        Ok(())
    }

    /// `--fx-shots DIR`: Sirius/Canopus (do Sol) e o Sol a 30 UA, m_branco 7 (SV_FX_MW), nos 3
    /// instrumentos × fiel/comprimida. SV_FX_KERNEL=gaussian troca o kernel do núcleo.
    pub fn fx_shots(video: &sdl3::VideoSubsystem, dir: PathBuf) -> Result<i32> {
        let t0 = Instant::now();
        let hyg = sv_catalog::find_hyg_file().context("catálogo HYG não encontrado (data/hyg)")?;
        let cat = sv_catalog::load_hyg(&hyg)?;
        let sun = cat
            .stars
            .iter()
            .find(|s| s.catalog_index != sv_core::Star::PROCEDURAL && cat.names.get(s.catalog_index as usize).is_some_and(|n| n.hyg_id == 0))
            .copied()
            .context("Sol não está no catálogo")?;
        let galaxy = Galaxy::new(cat.stars.clone(), sv_catalog::completeness_mag());
        let lut = sv_core::color::build_color_lut(sv_core::color::DEFAULT_WHITE_K);
        let table = galaxy.faint_rgb_table(&lut);
        let e = Env { galaxy, table, lut };
        println!("catálogo ({} estrelas) + galáxia em {:.1} s", cat.stars.len(), t0.elapsed().as_secs_f64());
        std::fs::create_dir_all(&dir)?;
        // SV_FX_RES=LxA troca a resolução (medida de custo em 1440p); SV_FX_NOVAL=1 sem validation.
        let (fw, fh) = match std::env::var("SV_FX_RES") {
            Ok(s) => crate::parse_res(&s)?,
            Err(_) => (W, H),
        };
        let validation = std::env::var("SV_FX_NOVAL").is_err();
        let cfg = RendererConfig { vsync: false, star_capacity: 20 << 20, validation, width: fw, height: fh, ..Default::default() };
        let mut gfx = create_gfx(video, "sv-render fx shots", fw, fh, true, cfg)?;
        let r = &mut gfx.renderer;
        setup(r, &e)?;
        {
            // Experimentos de custo/aparência: SV_FX_CUT, SV_FX_VIS, SV_FX_START, SV_FX_NEEDLES, SV_PSF_*.
            let mut t = r.tuning();
            t.fx_cut = env_f64("SV_FX_CUT", t.fx_cut as f64) as f32;
            t.fx_visible = env_f64("SV_FX_VIS", t.fx_visible as f64) as f32;
            t.fx_start = env_f64("SV_FX_START", t.fx_start as f64) as f32;
            t.eye_needles = env_f64("SV_FX_NEEDLES", t.eye_needles as f64) as u32;
            t.psf_fwhm_px = env_f64("SV_PSF_FWHM", t.psf_fwhm_px as f64) as f32;
            t.psf_spike_angle_deg = env_f64("SV_PSF_ANGLE", t.psf_spike_angle_deg as f64) as f32;
            t.psf_halo_fraction = env_f64("SV_PSF_HALO", t.psf_halo_fraction as f64) as f32;
            let t0 = Instant::now();
            r.set_tuning(t);
            let (norm, ld, rt) = r.psf_info();
            println!("PSF: λ/D = {ld:.3} px, R_t = {rt:.1} px, normalização RGB = {norm:.4?} ({:.2} s)", t0.elapsed().as_secs_f64());
        }
        let (w, h) = r.extent();
        let kernel = if std::env::var("SV_FX_KERNEL").is_ok_and(|k| k.starts_with('g')) { Kernel::Gaussian } else { Kernel::Compact };
        let mw = env_f64("SV_FX_MW", 7.0);
        let fov = 60.0f32;
        let focal = 0.5 * h as f64 / (0.5 * (fov as f64).to_radians()).tan();
        let au = 4.848_136_8e-6;
        let sirius = gal_dir(227.23, -8.89);
        let canopus = gal_dir(261.21, -25.29);
        let sun_cam = sun.pos - DVec3::X * 30.0 * au;
        // (nome, câmera, direção de visada, alvo do recorte)
        let scenes = [("fx_sirius", sun.pos, (sirius + canopus).normalize(), sirius), ("fx_sun30au", sun_cam, DVec3::X, DVec3::X)];
        let only = std::env::var("SV_SHOTS").unwrap_or_default();
        for (name, cam, fwd, target) in scenes {
            if !only.is_empty() && !only.split(',').any(|x| name.starts_with(x)) {
                continue;
            }
            let view = look_at(fwd);
            let m_lim = app_m_lim(mw);
            let loaded = load(r, &e.galaxy, cam, &view, fov, w as f32 / h as f32, m_lim, 16e6)?;
            let m_eff = loaded.m_lim_eff.min(m_lim) as f32;
            // A estrela-alvo vai pela lista near só no caso do Sol (a câmera está a 30 UA dele).
            let near: Vec<NearStar> = if name == "fx_sun30au" { vec![sun.to_near(cam)] } else { Vec::new() };
            let pc = view.as_dmat3() * target;
            let (tx, ty) = (0.5 * w as f64 + pc.x * focal / -pc.z, 0.5 * h as f64 - pc.y * focal / -pc.z);
            let (cw, ch) = (400u32, 300u32);
            let crop = ((tx - cw as f64 / 2.0).clamp(0.0, (w - cw) as f64) as u32, (ty - ch as f64 / 2.0).clamp(0.0, (h - ch) as f64) as u32, cw, ch);
            let mut tiles = Vec::new();
            for comp in [Compression::Faithful, Compression::Compressed] {
                for inst in [Instrument::Compact, Instrument::Telescope, Instrument::Eye] {
                    let fp = FrameParams { dither: true, kernel, instrument: inst, compression: comp, ..sky_frame(cam, view, fov, mw, m_eff, true, true) };
                    let mut dr = draws(r, &loaded, &fp);
                    for d in &mut dr {
                        d.near_radius = 0.01;
                    }
                    converge(r, &fp, &dr)?;
                    let file = dir.join(format!(
                        "{name}_{}_{}.png",
                        match inst {
                            Instrument::Compact => "compacto",
                            Instrument::Telescope => "telescopio",
                            Instrument::Eye => "olho",
                        },
                        if comp == Compression::Compressed { "comprimida" } else { "fiel" }
                    ));
                    r.request_screenshot(file.clone());
                    let profile = env_f64("SV_FX_PROFILE", 0.0) != 0.0;
                    if profile {
                        r.request_hdr_readback();
                    }
                    r.render(&fp, &dr, &near, Vec3::ZERO, None)?;
                    if let Some(img) = r.take_hdr_readback().filter(|_| profile) {
                        // Linha horizontal a partir do alvo (diagnóstico dos raios).
                        let (cx, cy) = (tx as u32, ty as u32);
                        let row: Vec<String> = (0..24)
                            .map(|k| {
                                let x = (cx + k * 8).min(w - 1);
                                let i = ((cy * w + x) * 4) as usize;
                                format!("{:.3}", img.data[i + 2])
                            })
                            .collect();
                        println!("    perfil B a partir de ({cx},{cy}), passo 8 px: {}", row.join(" "));
                    }
                    for _ in 0..3 {
                        r.render(&fp, &dr, &near, Vec3::ZERO, None)?;
                    }
                    // Média de 40 quadros (os tempos de um quadro só oscilam muito).
                    let (mut bright, mut cull, mut nearms) = (0.0f32, 0.0f32, 0.0f32);
                    const N_AVG: usize = 40;
                    for _ in 0..N_AVG {
                        r.render(&fp, &dr, &near, Vec3::ZERO, None)?;
                        let s = r.stats();
                        bright += s.gpu_bright_ms / N_AVG as f32;
                        cull += s.gpu_bright_cull_ms / N_AVG as f32;
                        nearms += s.gpu_near_ms / N_AVG as f32;
                    }
                    let s = r.stats();
                    println!(
                        "{}: passe brilhante {} desenhadas de {} nos prefixos ({} draws), {:.3} ms GPU (seleção {:.3}); near {:.3} ms; comprimidas {}",
                        file.file_name().unwrap().to_string_lossy(),
                        s.bright_drawn,
                        s.bright_stars,
                        s.bright_draws,
                        bright,
                        cull,
                        nearms,
                        s.compressed_stars
                    );
                    tiles.push(file);
                }
            }
            grid(&tiles, 3, None, &dir.join(format!("{name}_grade.png")))?;
            grid(&tiles, 3, Some(crop), &dir.join(format!("{name}_grade_recorte.png")))?;
            // Recorte 96×72 ampliado 4× (vizinho mais próximo) em volta do alvo, por imagem.
            let (zx, zy) = ((tx - 48.0).clamp(0.0, (w - 96) as f64) as u32, (ty - 36.0).clamp(0.0, (h - 72) as f64) as u32);
            for t in &tiles {
                crate::crop_png(t, zx, zy, 96, 72, 4)?;
            }
            free(r, loaded);
            for _ in 0..3 {
                r.render(&FrameParams::default(), &[], &[], Vec3::ZERO, None)?;
            }
        }
        Ok(report_validation(r))
    }

    pub fn run_tests(video: &sdl3::VideoSubsystem, which: &str) -> Result<i32> {
        let e = env();
        let mut code = 0;
        let has = |k: &str| which == "all" || which.split(',').any(|x| x == k);
        if has("field") {
            code |= field_test(video, &e)?;
        }
        if has("stars") {
            code |= star_test(video, &e)?;
        }
        if has("unres") {
            code |= unresolved_test(video, &e)?;
        }
        if has("cons") {
            code |= conservation_test(video, &e)?;
        }
        Ok((code != 0) as i32)
    }
}
