//! spaceviewer — simulador da Via Láctea (Rust + Vulkan/ash + SDL3).

mod hud;
mod streamer;

use std::ffi::CString;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use glam::{DVec3, Vec2, Vec3};
use sdl3::event::{Event, WindowEvent};
use sdl3::keyboard::{Keycode, Scancode};
use sdl3::mouse::MouseButton;
use sv_core::frame::SUN_POS;
use sv_core::{color, photometry, NearStar, Star, StarKind};
use sv_galaxy::Galaxy;
use sv_nav::{format_distance, format_speed, Camera, Controller, NavInput, ViewSettings, WhiteBalance};
use sv_render::{egui, FrameParams, Renderer, RendererConfig, StarDraw};

use crate::streamer::{CullParams, StarFilter, Streamer};

struct Args {
    screenshot: Option<PathBuf>,
    max_frames: u32,
    res: (u32, u32),
    hidden: bool,
    vsync: bool,
    fullscreen: bool,
    m_white: Option<f64>,
    look: Option<(f64, f64)>,
    from: Option<DVec3>,
    budget_m: f64,
    no_hud: bool,
    motion_blur: bool,
    fov_deg: f64,
    bench: Option<u32>,
    filter: Option<String>,
    instrument: Option<String>,
    compress: bool,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        screenshot: None,
        max_frames: 3000,
        res: (1600, 900),
        hidden: false,
        vsync: true,
        fullscreen: false,
        m_white: None,
        look: None,
        from: None,
        budget_m: 6.0,
        no_hud: false,
        motion_blur: false,
        fov_deg: 60.0,
        bench: None,
        filter: None,
        instrument: None,
        compress: false,
    };
    let mut it = std::env::args().skip(1);
    let nums = |s: &str| -> Result<Vec<f64>> {
        s.split(|c| c == ',' || c == 'x').map(|v| v.trim().parse::<f64>().map_err(|e| anyhow!("{v}: {e}"))).collect()
    };
    while let Some(f) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow!("falta o valor de {f}"));
        match f.as_str() {
            "--screenshot" => {
                a.screenshot = Some(PathBuf::from(val()?));
                a.hidden = true;
            }
            "--frames" => a.max_frames = val()?.parse()?,
            "--res" => {
                let v = nums(&val()?)?;
                a.res = (v[0] as u32, v[1] as u32);
            }
            "--hidden" => a.hidden = true,
            "--no-vsync" => a.vsync = false,
            "--fullscreen" => a.fullscreen = true,
            "--m-white" => a.m_white = Some(val()?.parse()?),
            "--look" => {
                let v = nums(&val()?)?;
                a.look = Some((v[0], v[1]));
            }
            "--from" => {
                let v = nums(&val()?)?;
                a.from = Some(DVec3::new(v[0], v[1], v[2]));
            }
            "--budget" => a.budget_m = val()?.parse()?,
            "--no-hud" => a.no_hud = true,
            "--motion-blur" => a.motion_blur = true,
            "--fov" => a.fov_deg = val()?.parse()?,
            "--filter" => a.filter = Some(val()?),
            "--instrument" => a.instrument = Some(val()?),
            "--compress" => a.compress = true,
            "--bench" => {
                a.bench = Some(val()?.parse()?);
                a.hidden = true;
                a.vsync = false;
            }
            "--help" | "-h" => {
                println!(
                    "spaceviewer [--res WxH] [--fullscreen] [--no-vsync] [--m-white M] [--fov graus] [--budget milhões]\n\
                     \x20           [--from x,y,z (pc, mundo)] [--look l,b (graus galácticos)] [--motion-blur] [--no-hud]\n\
                     \x20           [--screenshot arquivo.png [--frames N]] [--hidden]"
                );
                std::process::exit(0);
            }
            other => return Err(anyhow!("opção desconhecida: {other}")),
        }
    }
    Ok(a)
}

fn kind_name(k: StarKind) -> &'static str {
    match k {
        StarKind::MainSequence => "sequência principal",
        StarKind::Subgiant => "subgigante",
        StarKind::Giant => "gigante",
        StarKind::Supergiant => "supergigante",
        StarKind::WhiteDwarf => "anã branca",
        StarKind::BrownDwarf => "anã marrom",
    }
}

fn spectral_letter(teff: f32) -> char {
    match teff {
        t if t >= 30000.0 => 'O',
        t if t >= 10000.0 => 'B',
        t if t >= 7500.0 => 'A',
        t if t >= 6000.0 => 'F',
        t if t >= 5200.0 => 'G',
        t if t >= 3700.0 => 'K',
        _ => 'M',
    }
}

fn star_name(catalog: &sv_catalog::Catalog, s: &Star) -> String {
    if s.catalog_index != Star::PROCEDURAL {
        if let Some(n) = catalog.names.get(s.catalog_index as usize) {
            return n.display_name();
        }
    }
    format!("estrela procedural ({})", spectral_letter(s.teff))
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = parse_args()?;

    // Deixa dois núcleos livres para o laço principal e a thread de seleção.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(1);
    rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("sv-gen-{i}")).build_global().ok();

    let sdl = sdl3::init().map_err(|e| anyhow!("SDL: {e}"))?;
    let video = sdl.video().map_err(|e| anyhow!("SDL video: {e}"))?;
    let mut wb = video.window("spaceviewer", args.res.0, args.res.1);
    wb.vulkan().resizable().position_centered();
    if args.hidden {
        wb.hidden();
    }
    let mut window = wb.build().map_err(|e| anyhow!("janela: {e}"))?;
    if args.fullscreen {
        window.set_fullscreen(true).ok();
    }
    let exts: Vec<CString> = window
        .vulkan_instance_extensions()
        .map_err(|e| anyhow!("extensões Vulkan: {e}"))?
        .into_iter()
        .map(|s| CString::new(s).unwrap())
        .collect();
    let (pw, ph) = window.size_in_pixels();
    let cfg = RendererConfig { width: pw, height: ph, vsync: args.vsync, ..Default::default() };
    let mut renderer = Renderer::new(cfg, &exts, |_entry, instance| {
        unsafe { window.vulkan_create_surface(instance.handle()) }.map_err(|e| anyhow!("surface: {e}"))
    })
    .context("criando o renderer Vulkan")?;
    log::info!("GPU: {}", renderer.device_name());

    // Catálogo real + galáxia procedural.
    let t0 = Instant::now();
    let catalog = match sv_catalog::find_hyg_file() {
        Some(p) => sv_catalog::load_hyg(&p).with_context(|| format!("lendo {}", p.display()))?,
        None => {
            log::warn!("catálogo HYG não encontrado (data/hyg); só estrelas procedurais");
            sv_catalog::Catalog { stars: Vec::new(), names: Vec::new() }
        }
    };
    let m_complete = if catalog.stars.is_empty() { f64::NEG_INFINITY } else { sv_catalog::completeness_mag() };
    let galaxy = Arc::new(Galaxy::new(catalog.stars.clone(), m_complete));
    log::info!("catálogo ({} estrelas) + galáxia prontos em {:.0} ms", catalog.stars.len(), t0.elapsed().as_secs_f64() * 1e3);
    let mut streamer = Streamer::new(galaxy.clone());
    if let Some(f) = &args.filter {
        let f = match f.as_str() {
            "todas" | "all" => StarFilter::All,
            "catalogo" | "catalog" => StarFilter::Catalog,
            "bayer" | "designated" => StarFilter::Designated,
            "nome" | "named" => StarFilter::Named,
            o => return Err(anyhow!("--filter {o}: use todas, catalogo, bayer ou nome")),
        };
        streamer.set_filter(&mut renderer, &catalog, f);
    }

    // Estado de vista e navegação.
    let mut settings = ViewSettings::default();
    if let Some(m) = args.m_white {
        settings.m_white = m;
    }
    settings.motion_blur = args.motion_blur;
    settings.hud_visible = !args.no_hud;
    let mut controller = Controller::default();
    if args.from.is_some() || args.look.is_some() {
        let pos = args.from.unwrap_or(controller.camera().pos);
        let (l, b) = args.look.unwrap_or((0.0, 0.0));
        let (l, b) = (l.to_radians(), b.to_radians());
        let dir = DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin());
        let up = if dir.z.abs() > 0.99 { DVec3::X } else { DVec3::Z };
        controller.set_camera(Camera::looking_at(pos, pos + dir, up));
    }
    let mut fov_y = (args.fov_deg as f32).to_radians();
    let mut e_min = 2e-4f32;
    let mut psf_sigma = 0.6f32;
    let mut saturation = 1.0f32;
    let mut kernel = sv_render::Kernel::Compact;
    let mut budget_m = args.budget_m;
    let chunks_per_radius = 3.0;
    let mut white_balance: Option<WhiteBalance> = None; // força o primeiro upload da LUT
    let mut lut_max = 1.0f32;
    let mut unresolved = true;
    let mut instrument = sv_render::Instrument::Telescope;
    let mut compression = sv_render::Compression::Faithful;
    match args.instrument.as_deref() {
        None | Some("telescopio") | Some("telescope") => {}
        Some("olho") | Some("eye") => instrument = sv_render::Instrument::Eye,
        Some("compacto") | Some("compact") => instrument = sv_render::Instrument::Compact,
        Some(o) => return Err(anyhow!("--instrument {o}: use telescopio, olho ou compacto")),
    }
    if args.compress {
        compression = sv_render::Compression::Compressed;
    }

    let mut hud = hud::Hud::new();
    let mut pump = sdl.event_pump().map_err(|e| anyhow!("eventos: {e}"))?;
    let mouse = sdl.mouse();
    let mut draws: Vec<StarDraw> = Vec::new();
    let mut near: Vec<NearStar> = Vec::new();
    let mut selected: Option<Star> = None;
    let mut dragging = false;
    let mut drag_px = 0.0f32;
    let mut down_pos = (0.0f32, 0.0f32);
    let mut last = Instant::now();
    let mut fps = 0.0f64;
    let mut frame_no = 0u64;
    let mut shot_no = 0u32;
    let mut shot_countdown: Option<u32> = None;
    let mut cpu_ms = 0.0f64;
    // --bench: (quadros medidos, soma de ms de CPU sem present, pior ms, soma de ms de GPU).
    let mut bench: Option<(u32, f64, f64, f64)> = None;

    'main: loop {
        frame_no += 1;
        let frame_start = Instant::now();
        let (w, h) = renderer.extent();
        let (ww, _) = window.size();
        // Fator janela(pontos) → pixels do alvo, e pixels por ponto do egui.
        let px_per_win = if ww > 0 && w > 0 { w as f32 / ww as f32 } else { 1.0 };
        let ppp = window.display_scale().max(1.0);
        let look_scale = 2.0 * (0.5 * fov_y).tan() / (h.max(1) as f32) * px_per_win;

        let mut input = NavInput::default();
        let mut click: Option<(f32, f32)> = None;
        for ev in pump.poll_iter() {
            match ev {
                Event::Quit { .. } => break 'main,
                Event::Window {
                    win_event:
                        WindowEvent::PixelSizeChanged(..) | WindowEvent::Resized(..) | WindowEvent::Minimized | WindowEvent::Restored,
                    ..
                } => {
                    let (nw, nh) = window.size_in_pixels();
                    let min = window.is_minimized();
                    renderer.resize(if min { 0 } else { nw }, if min { 0 } else { nh });
                }
                Event::Window { win_event: WindowEvent::MouseLeave, .. } => hud.pointer_gone(),
                Event::MouseMotion { x, y, xrel, yrel, .. } => {
                    if dragging {
                        drag_px += xrel.abs() + yrel.abs();
                        input.look += Vec2::new(xrel, -yrel) * look_scale;
                    } else {
                        hud.pointer_moved(x * px_per_win / ppp, y * px_per_win / ppp);
                    }
                }
                Event::MouseButtonDown { mouse_btn, x, y, .. } => {
                    hud.pointer_moved(x * px_per_win / ppp, y * px_per_win / ppp);
                    if mouse_btn == MouseButton::Left && !hud.wants_pointer() {
                        dragging = true;
                        drag_px = 0.0;
                        down_pos = (x * px_per_win, y * px_per_win);
                        mouse.set_relative_mouse_mode(&window, true);
                    } else if mouse_btn == MouseButton::Left {
                        hud.pointer_button(egui::PointerButton::Primary, true);
                    }
                }
                Event::MouseButtonUp { mouse_btn: MouseButton::Left, .. } => {
                    if dragging {
                        dragging = false;
                        mouse.set_relative_mouse_mode(&window, false);
                        if drag_px < 4.0 {
                            click = Some(down_pos);
                        }
                    } else {
                        hud.pointer_button(egui::PointerButton::Primary, false);
                    }
                }
                Event::MouseWheel { x, y, .. } => {
                    if hud.wants_pointer() {
                        hud.wheel(x, y);
                    } else {
                        input.speed_notches += y;
                    }
                }
                Event::KeyDown { keycode: Some(k), repeat, .. } => match k {
                    Keycode::LeftBracket => settings.exposure_down(),
                    Keycode::RightBracket => settings.exposure_up(),
                    _ if repeat => {}
                    Keycode::Escape => break 'main,
                    Keycode::Backslash => settings.reset_exposure(),
                    Keycode::F1 => settings.toggle_hud(),
                    Keycode::M => settings.toggle_motion_blur(),
                    Keycode::T => settings.cycle_tonemap(),
                    Keycode::K => {
                        kernel = match kernel {
                            sv_render::Kernel::Compact => sv_render::Kernel::Gaussian,
                            sv_render::Kernel::Gaussian => sv_render::Kernel::Compact,
                        }
                    }
                    Keycode::B => settings.toggle_white_balance(),
                    Keycode::P => settings.toggle_dust(),
                    Keycode::U => unresolved = !unresolved,
                    Keycode::N => {
                        let f = streamer.filter().next();
                        streamer.set_filter(&mut renderer, &catalog, f);
                    }
                    Keycode::I => {
                        instrument = match instrument {
                            sv_render::Instrument::Telescope => sv_render::Instrument::Eye,
                            sv_render::Instrument::Eye => sv_render::Instrument::Compact,
                            sv_render::Instrument::Compact => sv_render::Instrument::Telescope,
                        }
                    }
                    Keycode::L => {
                        compression = match compression {
                            sv_render::Compression::Faithful => sv_render::Compression::Compressed,
                            sv_render::Compression::Compressed => sv_render::Compression::Faithful,
                        }
                    }
                    Keycode::V => controller.toggle_auto_speed(),
                    Keycode::X => controller.stop(),
                    Keycode::H => {
                        controller.go_home();
                        selected = None;
                    }
                    Keycode::Backspace => selected = None,
                    Keycode::G => {
                        let target = selected.or_else(|| streamer.nearest(controller.camera().pos).map(|n| n.star));
                        if let Some(s) = target {
                            selected = Some(s);
                            controller.fly_to(s.pos, (8.0 * s.radius_pc()).max(1e-9));
                        }
                    }
                    Keycode::C => {
                        if let Some(s) = selected {
                            controller.look_at(s.pos);
                        }
                    }
                    Keycode::F11 => {
                        let fs = !matches!(window.fullscreen_state(), sdl3::video::FullscreenType::Off);
                        window.set_fullscreen(!fs).ok();
                    }
                    Keycode::F12 => {
                        shot_no += 1;
                        std::fs::create_dir_all("screenshots").ok();
                        renderer.request_screenshot(PathBuf::from(format!("screenshots/shot-{shot_no:03}.png")));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        {
            let ks = pump.keyboard_state();
            let axis = |pos: Scancode, neg: Scancode| ks.is_scancode_pressed(pos) as i32 as f32 - ks.is_scancode_pressed(neg) as i32 as f32;
            input.translate = Vec3::new(axis(Scancode::D, Scancode::A), axis(Scancode::R, Scancode::F), axis(Scancode::W, Scancode::S));
            input.roll = axis(Scancode::E, Scancode::Q);
            input.boost = ks.is_scancode_pressed(Scancode::LShift) || ks.is_scancode_pressed(Scancode::RShift);
            input.brake = ks.is_scancode_pressed(Scancode::Space);
        }

        let dt = last.elapsed().as_secs_f64();
        last = Instant::now();
        fps = if fps == 0.0 { 1.0 / dt.max(1e-6) } else { fps * 0.95 + 0.05 / dt.max(1e-6) };

        if w == 0 || h == 0 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }

        // Balanço de branco → LUT de cor.
        if white_balance != Some(settings.white_balance) {
            let lut = color::build_color_lut(settings.white_balance.reference_k());
            lut_max = lut.iter().map(|c| c[0].max(c[1]).max(c[2])).fold(1e-6, f32::max);
            renderer.set_color_lut(&lut);
            renderer.set_unresolved_table(&galaxy.faint_rgb_table(&lut), 297, 6)?;
            white_balance = Some(settings.white_balance);
        }

        // Navegação.
        if let (Some(n), Some((i, ..))) = (args.bench, bench) {
            // Roteiro do benchmark: gira devagar e, na metade, sobe a exposição (troca de níveis).
            input.look.x += 0.004;
            if i == n / 2 {
                settings.m_white += 1.5;
            }
        }
        let motion = controller.update(dt, &input);
        let cam = motion.now;
        let cam_open = if settings.motion_blur { motion.shutter_open } else { motion.now };

        // Streaming: a mesma magnitude limite vale para a seleção e para o corte por estrela.
        // `e_min` é energia em V (antes da poeira); o que fica abaixo dela vai para a luz não
        // resolvida, então o corte por estrela e o passe difuso usam exatamente o mesmo m_lim.
        // Zoom de câmera (abertura relativa constante): a abertura cresce com a distância focal, então
        // fechar o campo junta mais luz de cada estrela ((tan 30° / tan(fov/2))², referência 60°) e o
        // brilho difuso por pixel não muda. `m_white` vale para o campo de 60°.
        let m_white_eff = settings.m_white + 5.0 * ((30f64).to_radians().tan() / (0.5 * fov_y as f64).tan()).log10();
        let m_lim = photometry::limiting_mag(m_white_eff, e_min as f64);
        streamer.update(&mut renderer, cam.pos, m_lim, budget_m * 1e6, chunks_per_radius);
        // Com filtro do catálogo todas as estrelas da camada estão carregadas: o orçamento não limita.
        let m_lim_eff = if streamer.filter() == StarFilter::All && streamer.m_lim_eff.is_finite() {
            m_lim.min(streamer.m_lim_eff)
        } else {
            m_lim
        };

        let exposure_scale = photometry::exposure_scale(m_white_eff);
        let e_cut_v = sv_render::cut_energy_v(exposure_scale as f32, m_lim_eff as f32);
        let frame = FrameParams {
            view_now: cam.view_rotation(),
            view_open: cam_open.view_rotation(),
            fov_y,
            exposure_scale: exposure_scale as f32,
            camera_pos: cam.pos,
            m_lim: m_lim_eff as f32,
            e_cut_v,
            dust: settings.dust,
            unresolved,
            unresolved_step_scale: 0.5,
            psf_sigma_px: psf_sigma,
            saturation_level: saturation,
            motion_blur: settings.motion_blur,
            tonemap: match settings.tonemap {
                sv_nav::Tonemap::Clip => sv_render::Tonemap::Clip,
                sv_nav::Tonemap::HuePreserving => sv_render::Tonemap::HuePreserve,
            },
            dither: true,
            kernel,
            instrument,
            compression,
            ..Default::default()
        };
        let tan_y = (0.5 * fov_y as f64).tan();
        let tan_x = tan_y * w as f64 / h as f64;
        let k = exposure_scale / (4.0 * std::f64::consts::PI);
        let view = glam::DMat3::from_quat(cam.orient.inverse());
        // Rastro por rotação durante o obturador, em px (pior caso nos cantos).
        let rot_angle = cam.orient.angle_between(cam_open.orient);
        let extra_margin_px = 1.5 * rot_angle / (2.0 * tan_y / h as f64);
        let cull = CullParams {
            cam_now: cam.pos,
            cam_open: cam_open.pos,
            view,
            tan_x,
            tan_y,
            height_px: h as f64,
            k,
            e_cut_v: e_cut_v as f64,
            lut_max: lut_max as f64,
            bright_energy: renderer.bright_energy_threshold(&frame) as f64,
            saturation: saturation as f64,
            extra_margin_px,
        };
        streamer.build_draws(&cull, &mut draws, &mut near);

        let nearest = streamer.nearest(cam.pos);
        if let Some(n) = nearest {
            controller.set_nearest_distance(n.dist);
        }

        // Seleção por clique.
        if let Some((px, py)) = click {
            let dc = DVec3::new((2.0 * px as f64 / w as f64 - 1.0) * tan_x, -(2.0 * py as f64 / h as f64 - 1.0) * tan_y, -1.0).normalize();
            let dir = cam.orient * dc;
            let max_angle = 12.0 * 2.0 * tan_y / h as f64;
            selected = streamer.pick(cam.pos, dir, max_angle, k, 4.0 * e_cut_v as f64);
        }

        // HUD.
        let stats = renderer.stats();
        let ss = streamer.stats;
        let ui = if settings.hud_visible {
            let project = |p: DVec3| -> Option<egui::Pos2> {
                let pc = view * (p - cam.pos);
                (pc.z < 0.0).then(|| {
                    let s = 0.5 * h as f64 / tan_y / -pc.z;
                    egui::pos2((0.5 * w as f64 + pc.x * s) as f32 / ppp, (0.5 * h as f64 - pc.y * s) as f32 / ppp)
                })
            };
            let describe = |s: &Star| -> Vec<String> {
                let d = (s.pos - cam.pos).length();
                let d_sun = (s.pos - SUN_POS).length();
                vec![
                    star_name(&catalog, s),
                    format!("{}, classe {}  {:.0} K  {:.3} R☉", kind_name(s.kind), spectral_letter(s.teff), s.teff, s.radius_rsun),
                    format!("M_V {:+.2}   m daqui {:+.2}", s.abs_mag(), photometry::apparent_mag(s.abs_mag(), d.max(1e-12))),
                    format!("distância {}   do Sol {}", format_distance(d), format_distance(d_sun)),
                ]
            };
            let gal_r = cam.pos.truncate().length();
            let mut filter_request: Option<StarFilter> = None;
            let frame_ui = hud.run((w, h), ppp, |ui| {
                if let Some(s) = selected {
                    if let Some(p) = project(s.pos) {
                        let painter = ui.ctx().layer_painter(egui::LayerId::background());
                        let col = egui::Color32::from_rgb(90, 220, 140);
                        painter.circle_stroke(p, 9.0, egui::Stroke::new(1.0, col));
                    }
                }
                egui::Window::new("spaceviewer").default_pos([10.0, 10.0]).resizable(false).show(ui.ctx(), |ui| {
                    ui.monospace(format!(
                        "{fps:6.1} fps   GPU {:.2} ms   CPU {cpu_ms:.2} ms",
                        stats.gpu_total_ms
                    ));
                    ui.monospace(format!(
                        "estrelas {:.2} M carregadas, {:.2} M enviadas, {} próximas",
                        ss.stars_loaded as f64 * 1e-6,
                        ss.stars_submitted as f64 * 1e-6,
                        ss.near_stars
                    ));
                    ui.monospace(format!(
                        "blocos {} ({} na tela, {} gerando)   seleção {:.1} ms",
                        ss.chunks_loaded, ss.chunks_drawn, ss.chunks_pending, ss.select_ms
                    ));
                    ui.monospace(format!(
                        "exposição m_branco {:+.2} (efetivo {:+.2} pelo zoom)   m_lim {:.2}{}",
                        settings.m_white,
                        m_white_eff,
                        m_lim_eff,
                        if m_lim_eff < m_lim - 1e-9 { format!(" (pedido {m_lim:.2}; limitado pelo orçamento)") } else { String::new() }
                    ));
                    ui.monospace(format!(
                        "velocidade {}{}   atual {}",
                        format_speed(controller.speed()),
                        if controller.auto_speed() { " (auto)" } else { "" },
                        format_speed(controller.current_speed())
                    ));
                    ui.monospace(format!(
                        "do Sol {}   R gal. {}   z {}",
                        format_distance((cam.pos - SUN_POS).length()),
                        format_distance(gal_r),
                        format_distance(cam.pos.z)
                    ));
                    if let Some(n) = nearest {
                        ui.monospace(format!("mais próxima: {} a {}", star_name(&catalog, &n.star), format_distance(n.dist)));
                    }
                    if let Some(s) = selected {
                        ui.separator();
                        for l in describe(&s) {
                            ui.monospace(l);
                        }
                    }
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut settings.motion_blur, "motion blur (M)");
                        ui.checkbox(&mut settings.dust, "poeira (P)");
                        ui.checkbox(&mut unresolved, "luz não resolvida (U)");
                        let mut soft = kernel == sv_render::Kernel::Gaussian;
                        if ui.checkbox(&mut soft, "perfil suave (K)").changed() {
                            kernel = if soft { sv_render::Kernel::Gaussian } else { sv_render::Kernel::Compact };
                        }
                        let mut sun_white = settings.white_balance == WhiteBalance::SunWhite;
                        if ui.checkbox(&mut sun_white, "Sol branco (B)").changed() {
                            settings.toggle_white_balance();
                        }
                        let mut hue = settings.tonemap == sv_nav::Tonemap::HuePreserving;
                        if ui.checkbox(&mut hue, "preservar matiz (T)").changed() {
                            settings.cycle_tonemap();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("estrelas (N):");
                        let mut f = streamer.filter();
                        for opt in [StarFilter::All, StarFilter::Catalog, StarFilter::Designated, StarFilter::Named] {
                            ui.selectable_value(&mut f, opt, opt.label());
                        }
                        if f != streamer.filter() {
                            filter_request = Some(f);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("instrumento (I):");
                        ui.selectable_value(&mut instrument, sv_render::Instrument::Telescope, "telescópio");
                        ui.selectable_value(&mut instrument, sv_render::Instrument::Eye, "olho");
                        ui.selectable_value(&mut instrument, sv_render::Instrument::Compact, "compacto");
                        let mut comp = compression == sv_render::Compression::Compressed;
                        if ui.checkbox(&mut comp, "limitar brilho (L)").changed() {
                            compression = if comp { sv_render::Compression::Compressed } else { sv_render::Compression::Faithful };
                        }
                        if compression == sv_render::Compression::Compressed && stats.compressed_stars > 0 {
                            ui.colored_label(
                                egui::Color32::from_rgb(255, 190, 80),
                                format!("{} estrelas com brilho comprimido", stats.compressed_stars),
                            );
                        }
                    });
                    let mut fov_deg = fov_y.to_degrees();
                    if ui.add(egui::Slider::new(&mut fov_deg, 10.0..=120.0).text("campo de visão (°)")).changed() {
                        fov_y = fov_deg.to_radians();
                    }
                    ui.add(egui::Slider::new(&mut e_min, 2e-5..=1e-2).logarithmic(true).text("energia mínima por estrela"));
                    ui.add(egui::Slider::new(&mut budget_m, 0.5..=24.0).text("orçamento (milhões de estrelas)"));
                    ui.add(egui::Slider::new(&mut psf_sigma, 0.4..=1.5).text("σ da PSF (px)"));
                    ui.add(egui::Slider::new(&mut saturation, 0.25..=4.0).logarithmic(true).text("nível de saturação"));
                    ui.separator();
                    ui.small("WASD/RF mover · QE rolar · arrastar: olhar · roda: velocidade · Shift ×10 · Espaço frear");
                    ui.small("[ ] exposição · \\ reset · clique: selecionar · G ir · C centrar · H casa · V auto · K perfil · I instrumento · L limitar · N filtro · P poeira · U luz difusa · F1 HUD · F12 foto");
                });
            });
            if let Some(f) = filter_request {
                streamer.set_filter(&mut renderer, &catalog, f);
            }
            Some(frame_ui)
        } else {
            None
        };

        renderer.render(&frame, &draws, &near, (cam.pos - cam_open.pos).as_vec3(), ui)?;
        cpu_ms = cpu_ms * 0.9 + 0.1 * frame_start.elapsed().as_secs_f64() * 1e3;

        if let Some(n) = args.bench {
            let ms = frame_start.elapsed().as_secs_f64() * 1e3;
            match &mut bench {
                None => {
                    if streamer.is_settled() && stats.pending_upload_stars == 0 && frame_no > 5 {
                        bench = Some((0, 0.0, 0.0, 0.0));
                    }
                }
                Some((i, sum, worst, gpu)) => {
                    *i += 1;
                    *sum += ms;
                    *worst = worst.max(ms);
                    *gpu += stats.gpu_total_ms as f64;
                    if *i >= n {
                        println!(
                            "bench {n} quadros {w}x{h}: quadro {:.3} ms médio (pior {:.2}), GPU {:.3} ms; {:.2} M carregadas, {:.2} M enviadas, {} blocos ({} na tela), m_lim {:.2}, falhas de alocação {}",
                            *sum / n as f64,
                            *worst,
                            *gpu / n as f64,
                            ss.stars_loaded as f64 * 1e-6,
                            ss.stars_submitted as f64 * 1e-6,
                            ss.chunks_loaded,
                            ss.chunks_drawn,
                            m_lim_eff,
                            ss.alloc_failures
                        );
                        break 'main;
                    }
                }
            }
        }

        // Modo screenshot automático: espera o streaming assentar e os uploads terminarem.
        if let Some(path) = &args.screenshot {
            match shot_countdown {
                None => {
                    let settled = streamer.is_settled() && stats.pending_upload_stars == 0 && frame_no > 5;
                    if settled || frame_no >= args.max_frames as u64 {
                        if !settled {
                            log::warn!("screenshot sem assentar: {} blocos ainda gerando", ss.chunks_pending);
                        }
                        renderer.request_screenshot(path.clone());
                        shot_countdown = Some(3);
                    }
                }
                Some(0) => {
                    println!(
                        "quadro {frame_no}: {:.2} M estrelas carregadas, {:.2} M enviadas, {} blocos ({} na tela), {} próximas, m_lim {:.2} (pedido {:.2}), GPU {:.2} ms",
                        ss.stars_loaded as f64 * 1e-6,
                        ss.stars_submitted as f64 * 1e-6,
                        ss.chunks_loaded,
                        ss.chunks_drawn,
                        ss.near_stars,
                        m_lim_eff,
                        m_lim,
                        stats.gpu_total_ms
                    );
                    break 'main;
                }
                Some(n) => shot_countdown = Some(n - 1),
            }
        }
    }
    Ok(())
}
