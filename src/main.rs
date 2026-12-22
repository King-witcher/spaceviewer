//! spaceviewer — simulador da Via Láctea (Rust + Vulkan/ash + SDL3).

mod hud;
mod meter;
mod perf;
mod streamer;
mod ui;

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
use sv_core::{color, photometry, NearStar, Star};
use sv_galaxy::Galaxy;
use sv_nav::{
    format_distance, AutoExposure, Camera, Controller, LumHistogram, NavInput, Prefs, Quantizer, ViewSettings,
    WhiteBalance, DEFAULT_M_WHITE, EXPOSURE_STEP_MAG,
};
use sv_render::{egui, FrameParams, Instrument, Renderer, RendererConfig, StarDraw};

use crate::streamer::{CullParams, StarFilter, Streamer};
use crate::ui::{star_info, UiAction, UiState};

struct Args {
    screenshot: Option<PathBuf>,
    max_frames: u32,
    res: (u32, u32),
    hidden: bool,
    vsync: Option<bool>,
    fullscreen: Option<bool>,
    m_white: Option<f64>,
    look: Option<(f64, f64)>,
    from: Option<DVec3>,
    budget_m: Option<f64>,
    no_hud: bool,
    motion_blur: Option<bool>,
    fov_deg: Option<f64>,
    bench: Option<u32>,
    filter: Option<String>,
    instrument: Option<String>,
    auto_exposure: Option<bool>,
    ui_scale: Option<f64>,
    select: Option<String>,
    approach: Option<f64>,
    open_settings: bool,
    show_help: bool,
    show_debug: bool,
    constellations: Option<String>,
}

const HELP_TEXT: &str = "\
spaceviewer [opções]
  --windowed | --fullscreen     janela ou tela cheia (padrão: tela cheia sem borda)
  --res LxA                     tamanho da janela (modo janela e --hidden)
  --no-vsync                    sem sincronia vertical
  --fov graus                   campo de visão vertical
  --m-white M                   exposição manual (magnitude que satura um pixel)
  --auto-exposure | --manual-exposure
  --motion-blur | --no-motion-blur
  --instrument telescopio|olho  --filter todas|catalogo|bayer|nome
  --constellations L            constelações: lista com figuras, limites, nomes (ou nada)
  --budget milhões              orçamento de estrelas
  --from x,y,z (pc, mundo)      --look l,b (graus galácticos)
  --select NOME                 seleciona uma estrela do catálogo (e olha para ela se não houver --look)
  --approach pc                 com --select: põe a câmera a essa distância da estrela, na linha Sol→estrela
  --ui-scale S                  escala da interface (0 = automática)
  --no-hud                      sem interface
  --open-settings | --show-help | --debug-overlay   abre o menu / a ajuda / o painel técnico
  --screenshot arquivo.png [--frames N]  foto automática (implica --hidden)
  --hidden                      janela invisível (sempre em modo janela, sem ler nem gravar configurações)
  --bench N                     mede N quadros";

fn parse_args() -> Result<Args> {
    let mut a = Args {
        screenshot: None,
        max_frames: 3000,
        res: (1600, 900),
        hidden: false,
        vsync: None,
        fullscreen: None,
        m_white: None,
        look: None,
        from: None,
        budget_m: None,
        no_hud: false,
        motion_blur: None,
        fov_deg: None,
        bench: None,
        filter: None,
        instrument: None,
        auto_exposure: None,
        ui_scale: None,
        select: None,
        approach: None,
        open_settings: false,
        show_help: false,
        show_debug: false,
        constellations: None,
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
            "--no-vsync" => a.vsync = Some(false),
            "--fullscreen" => a.fullscreen = Some(true),
            "--windowed" => a.fullscreen = Some(false),
            "--m-white" => a.m_white = Some(val()?.parse()?),
            "--look" => {
                let v = nums(&val()?)?;
                a.look = Some((v[0], v[1]));
            }
            "--from" => {
                let v = nums(&val()?)?;
                a.from = Some(DVec3::new(v[0], v[1], v[2]));
            }
            "--budget" => a.budget_m = Some(val()?.parse()?),
            "--no-hud" => a.no_hud = true,
            "--motion-blur" => a.motion_blur = Some(true),
            "--no-motion-blur" => a.motion_blur = Some(false),
            "--auto-exposure" => a.auto_exposure = Some(true),
            "--manual-exposure" => a.auto_exposure = Some(false),
            "--fov" => a.fov_deg = Some(val()?.parse()?),
            "--filter" => a.filter = Some(val()?),
            "--instrument" => a.instrument = Some(val()?),
            "--ui-scale" => a.ui_scale = Some(val()?.parse()?),
            "--select" => a.select = Some(val()?),
            "--approach" => a.approach = Some(val()?.parse()?),
            "--open-settings" => a.open_settings = true,
            "--show-help" => a.show_help = true,
            "--debug-overlay" => a.show_debug = true,
            "--constellations" => a.constellations = Some(val()?),
            "--bench" => {
                a.bench = Some(val()?.parse()?);
                a.hidden = true;
                a.vsync = Some(false);
            }
            "--help" | "-h" => {
                println!("{HELP_TEXT}");
                std::process::exit(0);
            }
            other => return Err(anyhow!("opção desconhecida: {other} (veja --help)")),
        }
    }
    Ok(a)
}

/// `%APPDATA%\spaceviewer\settings.txt`, `~/Library/Application Support/spaceviewer/settings.txt` no
/// macOS, ou `~/.config/spaceviewer/settings.txt`.
fn prefs_path() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    if let Some(h) = std::env::var_os("HOME") {
        return Some(PathBuf::from(h).join("Library/Application Support/spaceviewer/settings.txt"));
    }
    let base = std::env::var_os("APPDATA").map(PathBuf::from).or_else(|| {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
    })?;
    Some(base.join("spaceviewer").join("settings.txt"))
}

fn load_prefs(path: &Option<PathBuf>) -> Prefs {
    let Some(p) = path else { return Prefs::default() };
    match std::fs::read_to_string(p) {
        Ok(t) => {
            let (prefs, warn) = Prefs::parse(&t);
            for w in warn {
                log::warn!("{}: {w}", p.display());
            }
            log::info!("configurações lidas de {}", p.display());
            prefs
        }
        Err(_) => Prefs::default(),
    }
}

fn save_prefs(path: &Option<PathBuf>, prefs: &Prefs) {
    let Some(p) = path else { return };
    let res = (|| -> std::io::Result<()> {
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = p.with_extension("txt.tmp");
        std::fs::write(&tmp, prefs.to_text())?;
        std::fs::rename(&tmp, p)
    })();
    match res {
        Ok(()) => log::info!("configurações gravadas em {}", p.display()),
        Err(e) => log::warn!("não consegui gravar {}: {e}", p.display()),
    }
}

fn instrument_of(key: &str) -> Instrument {
    if key == "olho" {
        Instrument::Eye
    } else {
        Instrument::Telescope
    }
}

fn instrument_label(i: Instrument) -> &'static str {
    match i {
        Instrument::Telescope => "Hubble fiel",
        Instrument::Eye => "Olho fiel",
    }
}

fn on_off(b: bool) -> &'static str {
    if b {
        "ligado"
    } else {
        "desligado"
    }
}

/// Medidor de luz do renderer (alimenta a exposição automática): histograma de log2(Y) do alvo
/// HDR, com ~2 quadros de atraso e sem esperar a GPU. Enquanto não há resultado (`None`), o laço
/// usa a leitura do alvo HDR (bloqueante, poucas vezes por segundo) como substituto.
fn renderer_meter(stats: &sv_render::RenderStats) -> Option<(LumHistogram, u64)> {
    stats
        .meter
        .map(|m| (LumHistogram { bins: m.bins, log2_min: m.log2_min, log2_max: m.log2_max }, m.frame))
}

/// `m_white` usado em cada quadro do renderer, para casar uma medição atrasada com a exposição
/// com que ela foi feita.
struct ExposureHistory(std::collections::VecDeque<(u64, f64)>);

impl ExposureHistory {
    fn push(&mut self, frame: u64, m: f64) {
        if self.0.len() >= 16 {
            self.0.pop_front();
        }
        self.0.push_back((frame, m));
    }

    fn at(&self, frame: u64) -> Option<f64> {
        self.0.iter().rev().find(|(f, _)| *f <= frame).or(self.0.front()).map(|(_, m)| *m)
    }
}

/// Galáxia + catálogo coerentes: o catálogo é desavermelhado com o modelo de poeira (as
/// magnitudes do HYG são as observadas e o render aplica a extinção), as estrelas sem paralaxe
/// recebem uma distância sorteada da posterior do modelo, e as procedurais são afinadas pela
/// completeza do catálogo vista do Sol.
fn build_galaxy(catalog: &mut sv_catalog::Catalog) -> Galaxy {
    let mut galaxy = Galaxy::new(Vec::new(), f64::NEG_INFINITY);
    if catalog.is_empty() {
        return galaxy;
    }
    let t0 = Instant::now();
    // tabela de extinção construída aqui, fora das closures paralelas abaixo (dentro delas os
    // outros threads do pool ficariam parados esperando a inicialização)
    sv_galaxy::sun::sun_extinction();
    catalog.apply_extinction(sv_galaxy::sun_av);
    let n = catalog.unplaced.len();
    let placed = catalog.place_unplaced(|u| {
        let (teff_spect, kind) = u.spect_hints();
        let h = sv_core::octree::splitmix64(u.names.hyg_id as u64 ^ 0x0D15_7A9C);
        let u01 = (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        galaxy.estimate_distance(&sv_galaxy::DistanceQuery { dir: u.dir_world(), v: u.names.mag as f64, bv: u.names.ci.map(f64::from), teff_spect, kind, u: u01 })
    });
    log::info!("catálogo: desavermelhado e {placed} de {n} estrelas sem paralaxe colocadas em {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    galaxy.set_catalog(catalog.stars.clone(), sv_catalog::completeness_mag());
    galaxy
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = parse_args()?;

    // Configurações: arquivo (fora do modo invisível) + linha de comando por cima.
    let path = if args.hidden { None } else { prefs_path() };
    let file_prefs = load_prefs(&path);
    let mut prefs = file_prefs.clone();
    if let Some(v) = args.m_white {
        prefs.m_white = v;
        if args.auto_exposure.is_none() {
            prefs.auto.enabled = false;
        }
    }
    if let Some(v) = args.motion_blur {
        prefs.motion_blur = v;
    }
    if let Some(v) = args.fov_deg {
        prefs.fov_deg = v;
    }
    if let Some(v) = args.budget_m {
        prefs.budget_m = v;
    }
    if let Some(v) = args.auto_exposure {
        prefs.auto.enabled = v;
    }
    if let Some(v) = args.ui_scale {
        prefs.ui_scale = v.max(0.0);
    }
    if let Some(v) = args.vsync {
        prefs.vsync = v;
    }
    if let Some(v) = args.fullscreen {
        prefs.fullscreen = v;
    }
    if let Some(f) = &args.filter {
        prefs.star_filter =
            StarFilter::from_key(f).ok_or_else(|| anyhow!("--filter {f}: use todas, catalogo, bayer ou nome"))?.key().to_owned();
    }
    match args.instrument.as_deref() {
        None => {}
        Some("telescopio") | Some("telescope") => prefs.instrument = "telescopio".into(),
        Some("olho") | Some("eye") => prefs.instrument = "olho".into(),
        Some(o) => return Err(anyhow!("--instrument {o}: use telescopio ou olho")),
    }
    if let Some(list) = &args.constellations {
        prefs.const_figures = false;
        prefs.const_bounds = false;
        prefs.const_names = false;
        for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match item {
                "figuras" | "linhas" | "lines" => prefs.const_figures = true,
                "limites" | "bounds" => prefs.const_bounds = true,
                "nomes" | "names" => prefs.const_names = true,
                "nada" | "none" => {}
                o => return Err(anyhow!("--constellations {o}: use figuras, limites, nomes ou nada")),
            }
        }
    }
    let start_prefs = prefs.clone();

    // Deixa dois núcleos livres para o laço principal e a thread de seleção.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(1);
    rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("sv-gen-{i}")).build_global().ok();

    // macOS: a SDL3 e o renderer carregam o mesmo loader do Vulkan (o dyld não acha o de /usr/local/lib).
    if let Some(lib) = sv_render::vulkan_library_path() {
        sdl3::hint::set("SDL_VULKAN_LIBRARY", &lib.to_string_lossy());
    }
    let sdl = sdl3::init().map_err(|e| anyhow!("SDL: {e}"))?;
    let video = sdl.video().map_err(|e| anyhow!("SDL video: {e}"))?;
    let mut wb = video.window("spaceviewer", args.res.0, args.res.1);
    // high_pixel_density: em telas Retina o alvo fica na resolução nativa (sem ele a SDL3 entrega
    // metade da resolução, ampliada); no Windows não muda nada.
    wb.vulkan().resizable().position_centered().high_pixel_density();
    // Tela cheia = "desktop" sem borda (SDL3 sem modo de vídeo explícito). O modo invisível fica
    // sempre em janela no tamanho de --res.
    let mut applied_fullscreen = !args.hidden && prefs.fullscreen;
    if args.hidden {
        wb.hidden();
    } else if applied_fullscreen {
        wb.fullscreen();
    }
    let mut window = wb.build().map_err(|e| anyhow!("janela: {e}"))?;
    window.sync();
    let exts: Vec<CString> = window
        .vulkan_instance_extensions()
        .map_err(|e| anyhow!("extensões Vulkan: {e}"))?
        .into_iter()
        .map(|s| CString::new(s).unwrap())
        .collect();
    let (pw, ph) = window.size_in_pixels();
    let cfg = RendererConfig { width: pw, height: ph, vsync: prefs.vsync, ..Default::default() };
    let mut renderer = Renderer::new(cfg, &exts, |_entry, instance| {
        unsafe { window.vulkan_create_surface(instance.handle()) }.map_err(|e| anyhow!("surface: {e}"))
    })
    .context("criando o renderer Vulkan")?;
    log::info!("GPU: {}", renderer.device_name());

    // Catálogo real + galáxia procedural.
    let t0 = Instant::now();
    let mut catalog = match sv_catalog::find_hyg_file() {
        Some(p) => sv_catalog::load_hyg(&p).with_context(|| format!("lendo {}", p.display()))?,
        None => {
            log::warn!("catálogo HYG não encontrado (data/hyg); só estrelas procedurais");
            sv_catalog::Catalog::default()
        }
    };
    let galaxy = Arc::new(build_galaxy(&mut catalog));
    let constellations = sv_catalog::Constellations::load(&catalog).context("constelações")?;
    log::info!("catálogo ({} estrelas) + galáxia prontos em {:.0} ms", catalog.stars.len(), t0.elapsed().as_secs_f64() * 1e3);
    let mut streamer = Streamer::new(galaxy.clone());

    // Navegação.
    let mut controller = Controller::default();
    let mut selected: Option<Star> = None;
    if let Some(q) = &args.select {
        let i = catalog.find(q).ok_or_else(|| anyhow!("--select {q}: estrela não encontrada no catálogo"))?;
        selected = Some(Star { catalog_index: i as u32, ..catalog.stars[i] });
    }
    if args.from.is_some() || args.look.is_some() || selected.is_some() {
        let mut pos = args.from.unwrap_or(controller.camera().pos);
        if let (Some(d), Some(s)) = (args.approach, selected) {
            pos = s.pos - (s.pos - SUN_POS).normalize_or(DVec3::X) * d;
        }
        let dir = match (args.look, selected) {
            (Some((l, b)), _) => {
                let (l, b) = (l.to_radians(), b.to_radians());
                DVec3::new(b.cos() * l.cos(), b.cos() * l.sin(), b.sin())
            }
            (None, Some(s)) => (s.pos - pos).normalize_or(DVec3::X),
            (None, None) => DVec3::X,
        };
        let up = if dir.z.abs() > 0.99 { DVec3::X } else { DVec3::Z };
        controller.set_camera(Camera::looking_at(pos, pos + dir, up));
    }
    let chunks_per_radius = 3.0;
    let mut white_balance: Option<WhiteBalance> = None; // força o primeiro upload da LUT
    let mut lut_max = 1.0f32;

    // Exposição automática.
    let mut ae = AutoExposure::new(prefs.auto, prefs.m_white);
    let mut ae_was_on = false;
    let mut m_lim_q = Quantizer::new(0.5, 0.35);
    let mut exposure_hist = ExposureHistory(Default::default());
    let mut last_readback = Instant::now();
    let mut readback_pending: Option<f64> = None;
    let mut ae_stable_frames = 0u32;
    let mut m_white_used = prefs.m_white;

    let mut hud = hud::Hud::new();
    let mut ui_state = UiState::new();
    ui_state.settings = args.open_settings;
    ui_state.help = args.show_help;
    ui_state.debug = args.show_debug;
    let mut perf = perf::Perf::new();
    let mut star_card: Option<((u64, u64, u64, u32), DVec3, Instant, star_info::StarInfo)> = None;

    let mut pump = sdl.event_pump().map_err(|e| anyhow!("eventos: {e}"))?;
    let mouse = sdl.mouse();
    let mut draws: Vec<StarDraw> = Vec::new();
    let mut near: Vec<NearStar> = Vec::new();
    let mut dragging = false;
    let mut drag_px = 0.0f32;
    let mut down_pos = (0.0f32, 0.0f32);
    // Mouse sobre a janela (pixels do alvo), para destacar a constelação sob ele.
    let mut mouse_px: Option<(f32, f32)> = None;
    let mut last = Instant::now();
    let mut frame_no = 0u64;
    let mut shot_no = 0u32;
    let mut shot_countdown: Option<u32> = None;
    // --bench: (quadros medidos, soma de ms de CPU sem present, pior ms, soma de ms de GPU).
    let mut bench: Option<(u32, f64, f64, f64)> = None;
    let mut settings_were_open = ui_state.settings;

    'main: loop {
        frame_no += 1;
        let frame_start = Instant::now();
        let now_t = hud.time();
        let (w, h) = renderer.extent();
        let (ww, _) = window.size();
        // Fator janela(pontos) → pixels do alvo, e pixels por ponto do egui (escala da interface).
        let px_per_win = if ww > 0 && w > 0 { w as f32 / ww as f32 } else { 1.0 };
        let display = window.display_scale().max(1.0);
        let ppp = if prefs.ui_scale > 0.0 {
            display * prefs.ui_scale as f32
        } else {
            display.max((h as f32 / 1080.0).clamp(1.0, 2.5))
        };
        let fov_y = (prefs.fov_deg as f32).to_radians();
        let look_scale = 2.0 * (0.5 * fov_y).tan() / (h.max(1) as f32) * px_per_win * prefs.mouse_sensitivity as f32;

        let mut input = NavInput::default();
        let mut click: Option<(f32, f32)> = None;
        for ev in pump.poll_iter() {
            let modal = ui_state.modal_open();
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
                Event::Window { win_event: WindowEvent::MouseLeave, .. } => {
                    hud.pointer_gone();
                    mouse_px = None;
                }
                Event::MouseMotion { x, y, xrel, yrel, .. } => {
                    if dragging {
                        drag_px += xrel.abs() + yrel.abs();
                        input.look += Vec2::new(xrel, -yrel) * look_scale;
                    } else {
                        hud.pointer_moved(x * px_per_win / ppp, y * px_per_win / ppp);
                        mouse_px = Some((x * px_per_win, y * px_per_win));
                    }
                }
                Event::MouseButtonDown { mouse_btn, x, y, .. } => {
                    hud.pointer_moved(x * px_per_win / ppp, y * px_per_win / ppp);
                    if mouse_btn == MouseButton::Left && !modal && !hud.wants_pointer() {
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
                    if modal || hud.wants_pointer() {
                        hud.wheel(x, y);
                    } else {
                        input.speed_notches += y;
                    }
                }
                Event::KeyDown { keycode: Some(k), repeat, .. } => {
                    // Teclas que valem sempre.
                    match k {
                        Keycode::Escape if !repeat => {
                            if ui_state.help {
                                ui_state.help = false;
                            } else {
                                ui_state.settings = !ui_state.settings;
                                if ui_state.settings && dragging {
                                    dragging = false;
                                    mouse.set_relative_mouse_mode(&window, false);
                                }
                            }
                            continue;
                        }
                        Keycode::F1 if !repeat => {
                            ui_state.help = !ui_state.help;
                            continue;
                        }
                        Keycode::F11 if !repeat => {
                            prefs.fullscreen = !prefs.fullscreen;
                            continue;
                        }
                        Keycode::F12 if !repeat => {
                            shot_no += 1;
                            std::fs::create_dir_all("screenshots").ok();
                            let p = PathBuf::from(format!("screenshots/shot-{shot_no:03}.png"));
                            ui_state.toast(now_t, format!("Foto: {}", p.display()));
                            renderer.request_screenshot(p);
                            continue;
                        }
                        _ => {}
                    }
                    if modal {
                        continue;
                    }
                    match k {
                        Keycode::LeftBracket | Keycode::RightBracket | Keycode::Backslash => {
                            let steps = match k {
                                Keycode::LeftBracket => -1,
                                Keycode::RightBracket => 1,
                                _ => 0,
                            };
                            if prefs.auto.enabled {
                                prefs.auto.bias_mag = if steps == 0 {
                                    0.0
                                } else {
                                    ((prefs.auto.bias_mag / EXPOSURE_STEP_MAG).round() + steps as f64) * EXPOSURE_STEP_MAG
                                }
                                .clamp(-10.0, 10.0);
                                ui_state.toast(now_t, format!("Compensação {:+.2} mag", prefs.auto.bias_mag));
                            } else {
                                let mut v = ViewSettings { m_white: prefs.m_white, ..ViewSettings::default() };
                                if steps == 0 {
                                    v.reset_exposure();
                                } else {
                                    v.adjust_exposure(steps);
                                }
                                prefs.m_white = v.m_white;
                                ui_state.toast(now_t, format!("Exposição m {:.2}", prefs.m_white));
                            }
                        }
                        _ if repeat => {}
                        Keycode::F2 => ui_state.hidden = !ui_state.hidden,
                        Keycode::F3 => ui_state.debug = !ui_state.debug,
                        Keycode::M => {
                            prefs.motion_blur = !prefs.motion_blur;
                            ui_state.toast(now_t, format!("Motion blur {}", on_off(prefs.motion_blur)));
                        }
                        Keycode::B => {
                            prefs.white_balance = match prefs.white_balance {
                                WhiteBalance::SunWhite => WhiteBalance::D65,
                                WhiteBalance::D65 => WhiteBalance::SunWhite,
                            };
                            ui_state.toast(now_t, prefs.white_balance.label());
                        }
                        Keycode::P => {
                            prefs.dust = !prefs.dust;
                            ui_state.toast(now_t, format!("Poeira {}", on_off(prefs.dust)));
                        }
                        Keycode::U => {
                            prefs.unresolved = !prefs.unresolved;
                            ui_state.toast(now_t, format!("Luz não resolvida {}", on_off(prefs.unresolved)));
                        }
                        Keycode::N => {
                            let f = StarFilter::from_key(&prefs.star_filter).unwrap_or(StarFilter::All).next();
                            prefs.star_filter = f.key().to_owned();
                            ui_state.toast(now_t, format!("Estrelas: {}", f.label()));
                        }
                        Keycode::L => {
                            prefs.const_figures = !prefs.const_figures;
                            ui_state.toast(now_t, format!("Figuras das constelações {}", if prefs.const_figures { "ligadas" } else { "desligadas" }));
                        }
                        Keycode::K => {
                            prefs.const_bounds = !prefs.const_bounds;
                            ui_state.toast(now_t, format!("Limites das constelações {}", if prefs.const_bounds { "ligados" } else { "desligados" }));
                        }
                        Keycode::I => {
                            prefs.instrument = if prefs.instrument == "olho" { "telescopio".into() } else { "olho".into() };
                            ui_state.toast(now_t, instrument_label(instrument_of(&prefs.instrument)));
                        }
                        Keycode::V => {
                            controller.toggle_auto_speed();
                            ui_state.toast(
                                now_t,
                                if controller.auto_speed() { "Velocidade automática" } else { "Velocidade manual" },
                            );
                        }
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
                                ui_state.toast(now_t, format!("Voando até {}", star_info::short_name(&catalog, &s)));
                            }
                        }
                        Keycode::C => {
                            if let Some(s) = selected {
                                controller.look_at(s.pos);
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        if !ui_state.modal_open() {
            let ks = pump.keyboard_state();
            let axis = |pos: Scancode, neg: Scancode| ks.is_scancode_pressed(pos) as i32 as f32 - ks.is_scancode_pressed(neg) as i32 as f32;
            input.translate = Vec3::new(axis(Scancode::D, Scancode::A), axis(Scancode::R, Scancode::F), axis(Scancode::W, Scancode::S));
            input.roll = axis(Scancode::E, Scancode::Q);
            input.boost = ks.is_scancode_pressed(Scancode::LShift) || ks.is_scancode_pressed(Scancode::RShift);
            input.brake = ks.is_scancode_pressed(Scancode::Space);
        }

        let dt = last.elapsed().as_secs_f64();
        last = Instant::now();

        // Mudanças de configuração que precisam ser aplicadas.
        if !args.hidden && prefs.fullscreen != applied_fullscreen {
            window.set_fullscreen(prefs.fullscreen).ok();
            applied_fullscreen = prefs.fullscreen;
        }
        let want_filter = StarFilter::from_key(&prefs.star_filter).unwrap_or(StarFilter::All);
        if want_filter != streamer.filter() {
            streamer.set_filter(&mut renderer, &catalog, want_filter);
        }
        if settings_were_open && !ui_state.settings {
            save_prefs(&path, &Prefs::merged_for_save(&file_prefs, &start_prefs, &prefs));
        }
        settings_were_open = ui_state.settings;

        if w == 0 || h == 0 {
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }

        // Balanço de branco → LUT de cor.
        if white_balance != Some(prefs.white_balance) {
            let lut = color::build_color_lut(prefs.white_balance.reference_k());
            lut_max = lut.iter().map(|c| c[0].max(c[1]).max(c[2])).fold(1e-6, f32::max);
            renderer.set_color_lut(&lut);
            renderer.set_unresolved_table(&galaxy.faint_rgb_table(&lut), 297, 6)?;
            white_balance = Some(prefs.white_balance);
            star_card = None;
        }

        // Navegação.
        if let (Some(n), Some((i, ..))) = (args.bench, bench) {
            // Roteiro do benchmark: gira devagar e, na metade, sobe a exposição (troca de níveis).
            input.look.x += 0.004;
            if i == n / 2 {
                prefs.m_white += 1.5;
            }
        }
        let motion = controller.update(dt, &input);
        let cam = motion.now;
        let cam_open = if prefs.motion_blur { motion.shutter_open } else { motion.now };

        // Exposição: manual (prefs.m_white) ou automática (medidor → m_white contínuo).
        let auto_on = prefs.auto.enabled;
        ae.config = prefs.auto;
        if auto_on && !ae_was_on {
            ae.reset_to(m_white_used);
            m_lim_q.reset();
            ae_stable_frames = 0;
        } else if !auto_on && ae_was_on {
            // Volta ao manual sem salto, no degrau de 0.25 mais próximo.
            prefs.m_white = (ae.m_white() / EXPOSURE_STEP_MAG).round() * EXPOSURE_STEP_MAG;
        }
        ae_was_on = auto_on;
        let shot_mode = args.screenshot.is_some();
        if auto_on {
            let stats = renderer.stats();
            if let Some((hist, f)) = renderer_meter(&stats) {
                if let Some(m) = exposure_hist.at(f) {
                    ae.feed(&hist, m);
                }
            }
        }
        let m_white = if auto_on {
            if shot_mode {
                ae.snap()
            } else {
                ae.step(dt)
            }
        } else {
            prefs.m_white
        };
        m_white_used = m_white;
        exposure_hist.push(renderer.stats().frame + 1, m_white);

        // Streaming: a mesma magnitude limite vale para a seleção e para o corte por estrela.
        // `e_min` é energia em V (antes da poeira); o que fica abaixo dela vai para a luz não
        // resolvida, então o corte por estrela e o passe difuso usam exatamente o mesmo m_lim.
        // Zoom de câmera (abertura relativa constante): a abertura cresce com a distância focal, então
        // fechar o campo junta mais luz de cada estrela ((tan 30° / tan(fov/2))², referência 60°) e o
        // brilho difuso por pixel não muda. `m_white` vale para o campo de 60°.
        // No automático o m_lim anda em degraus de 0.5 mag com histerese (mudá-lo reconstrói os mapas
        // da luz não resolvida); a luz total se conserva para qualquer m_lim.
        let m_white_eff = m_white + 5.0 * ((30f64).to_radians().tan() / (0.5 * fov_y as f64).tan()).log10();
        let m_lim_raw = photometry::limiting_mag(m_white_eff, prefs.e_min);
        let m_lim = if auto_on { m_lim_q.update(m_lim_raw) } else { m_lim_raw };
        streamer.update(&mut renderer, cam.pos, m_lim, prefs.budget_m * 1e6, chunks_per_radius);
        // Com filtro do catálogo todas as estrelas da camada estão carregadas: o orçamento não limita.
        let m_lim_eff = if streamer.filter() == StarFilter::All && streamer.m_lim_eff.is_finite() {
            m_lim.min(streamer.m_lim_eff)
        } else {
            m_lim
        };

        // Energia HDR com o branco da tela = 1: uma estrela de magnitude m_white_eff deposita 1.
        let exposure_scale = photometry::exposure_scale(m_white_eff);
        let e_cut_v = sv_render::cut_energy_v(exposure_scale as f32, m_lim_eff as f32);
        let instrument = instrument_of(&prefs.instrument);
        let frame = FrameParams {
            view_now: cam.view_rotation(),
            view_open: cam_open.view_rotation(),
            fov_y,
            exposure_scale: exposure_scale as f32,
            camera_pos: cam.pos,
            m_lim: m_lim_eff as f32,
            e_cut_v,
            dust: prefs.dust,
            unresolved: prefs.unresolved,
            unresolved_step_scale: 0.5,
            motion_blur: prefs.motion_blur,
            dither: true,
            instrument,
            meter: auto_on,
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
            bright_energy: renderer.bright_energy_threshold() as f64,
            extra_margin_px,
        };
        streamer.build_draws(&cull, &mut draws, &mut near);

        let nearest = streamer.nearest(cam.pos);
        if let Some(n) = nearest {
            controller.set_nearest_distance(n.dist);
        }

        // Direção de mundo de um pixel da tela.
        let pixel_dir = |px: f32, py: f32| {
            cam.orient * DVec3::new((2.0 * px as f64 / w as f64 - 1.0) * tan_x, -(2.0 * py as f64 / h as f64 - 1.0) * tan_y, -1.0).normalize()
        };

        // Seleção por clique.
        if let Some((px, py)) = click {
            let max_angle = 12.0 * 2.0 * tan_y / h as f64;
            selected = streamer.pick(cam.pos, pixel_dir(px, py), max_angle, k, 4.0 * e_cut_v as f64);
        }

        // Constelação destacada: a que está sob o mouse ou, sem ela, a da estrela selecionada
        // (pela direção vista do Sol, como os limites).
        let sky_on = prefs.const_figures || prefs.const_bounds;
        let hover = match mouse_px {
            Some((px, py)) if sky_on && !dragging && !ui_state.modal_open() && !hud.wants_pointer() => {
                constellations.at(pixel_dir(px, py)).map(|c| (c, egui::pos2(px / ppp, py / ppp)))
            }
            _ => None,
        };
        let highlight = hover.map(|h| h.0).or_else(|| selected.and_then(|s| constellations.at(s.pos - SUN_POS)));

        // Ficha da estrela (refeita quando a estrela muda ou, com a câmera andando, ~3×/s).
        match selected {
            None => star_card = None,
            Some(s) => {
                let key = star_info::star_key(&s);
                let stale = match &star_card {
                    None => true,
                    Some((k0, c0, t0, _)) => *k0 != key || (*c0 != cam.pos && t0.elapsed().as_secs_f64() > 0.3),
                };
                if stale {
                    let info = star_info::build(&catalog, &galaxy, &s, cam.pos, prefs.dust, prefs.white_balance);
                    star_card = Some((key, cam.pos, Instant::now(), info));
                }
            }
        }

        // Interface.
        let stats = renderer.stats();
        let ss = streamer.stats;
        let ui = if !args.no_hud {
            let project = |p: DVec3| -> Option<egui::Pos2> {
                let pc = view * (p - cam.pos);
                (pc.z < 0.0).then(|| {
                    let s = 0.5 * h as f64 / tan_y / -pc.z;
                    egui::pos2((0.5 * w as f64 + pc.x * s) as f32 / ppp, (0.5 * h as f64 - pc.y * s) as f32 / ppp)
                })
            };
            let marker = selected.and_then(|s| project(s.pos).map(|p| (p, star_info::short_name(&catalog, &s))));
            let debug_lines: Vec<String> = if ui_state.debug {
                let gal_r = cam.pos.truncate().length();
                let mut v = vec![
                    format!("GPU {:.2} ms  (pontos {:.2}, brilhantes {:.2}, próximas {:.2}, difusa {:.2})", stats.gpu_total_ms, stats.gpu_points_ms, stats.gpu_bright_ms, stats.gpu_near_ms, stats.gpu_unresolved_draw_ms),
                    format!(
                        "estrelas {:.2} M carregadas, {:.2} M enviadas, {} próximas",
                        ss.stars_loaded as f64 * 1e-6,
                        ss.stars_submitted as f64 * 1e-6,
                        ss.near_stars
                    ),
                    format!("blocos {} ({} na tela, {} gerando)  seleção {:.1} ms", ss.chunks_loaded, ss.chunks_drawn, ss.chunks_pending, ss.select_ms),
                    format!(
                        "m_branco {m_white:+.2} (efetivo {m_white_eff:+.2})  m_lim {m_lim_eff:.2}{}",
                        if m_lim_eff < m_lim - 1e-9 { format!(" (pedido {m_lim:.2}, orçamento)") } else { String::new() }
                    ),
                    format!(
                        "do Sol {}  R gal. {}  z {}",
                        format_distance((cam.pos - SUN_POS).length()),
                        format_distance(gal_r),
                        format_distance(cam.pos.z)
                    ),
                ];
                if auto_on {
                    v.push(match ae.last {
                        Some(m) => format!(
                            "auto: alvo m {:+.2}  quantil {:.3}  média {:.4}  ({:+.2} stops)",
                            ae.target_m_white(),
                            m.quantile_log2.exp2(),
                            m.mean_log2.exp2(),
                            m.correction_stops
                        ),
                        None => "auto: sem medição ainda".into(),
                    });
                }
                if let Some(n) = nearest {
                    v.push(format!("mais próxima: {} a {}", star_info::short_name(&catalog, &n.star), format_distance(n.dist)));
                }
                if ss.alloc_failures > 0 {
                    v.push(format!("falhas de alocação: {}", ss.alloc_failures));
                }
                v
            } else {
                Vec::new()
            };
            let info = ui::FrameInfo {
                time: now_t,
                speed_target: controller.speed(),
                speed_now: controller.current_speed(),
                auto_speed: controller.auto_speed(),
                autopilot: controller.autopilot_active(),
                perf: &perf,
                marker,
                star: star_card.as_ref().map(|c| &c.3),
                debug_lines: &debug_lines,
                filter: streamer.filter(),
                m_white_now: m_white,
                screen_pts: egui::vec2(w as f32 / ppp, h as f32 / ppp),
                sky: sky_on.then(|| ui::constellations::Overlay {
                    data: &constellations,
                    catalog: &catalog,
                    view: ui::constellations::SkyView {
                        cam: cam.pos,
                        view,
                        size: egui::vec2(w as f32 / ppp, h as f32 / ppp),
                        focal: 0.5 * h as f64 / tan_y / ppp as f64,
                    },
                    figures: prefs.const_figures,
                    bounds: prefs.const_bounds,
                    names: prefs.const_names,
                    highlight,
                    pointer: hover.map(|h| h.1),
                }),
            };
            let mut actions = Vec::new();
            let frame_ui = hud.run((w, h), ppp, |ui| actions = ui::draw(ui, &mut ui_state, &info, &mut prefs));
            for a in actions {
                match a {
                    UiAction::Quit => break 'main,
                    UiAction::Deselect => selected = None,
                    UiAction::SetFilter(f) => prefs.star_filter = f.key().to_owned(),
                    UiAction::ResetPrefs => {
                        let keep_fullscreen = prefs.fullscreen;
                        prefs = Prefs { fullscreen: keep_fullscreen, ..Prefs::default() };
                    }
                    UiAction::ResetExposure => prefs.m_white = DEFAULT_M_WHITE,
                }
            }
            Some(frame_ui)
        } else {
            None
        };

        // Medidor substituto (leitura do alvo HDR): a cada quadro no modo screenshot, 2×/s fora dele.
        let want_readback = auto_on
            && renderer_meter(&stats).is_none()
            && readback_pending.is_none()
            && (shot_mode || last_readback.elapsed().as_secs_f64() > 0.5);
        if want_readback {
            renderer.request_hdr_readback();
            readback_pending = Some(m_white);
            last_readback = Instant::now();
        }

        let cpu_ms = frame_start.elapsed().as_secs_f64() * 1e3;
        renderer.render(&frame, &draws, &near, (cam.pos - cam_open.pos).as_vec3(), ui)?;
        perf.frame(dt, cpu_ms, stats.gpu_total_ms);

        if let Some(m_used) = readback_pending.take() {
            if let Some(img) = renderer.take_hdr_readback() {
                let hist = meter::histogram_from_hdr(&img, 2);
                ae.feed(&hist, m_used);
            }
        }
        if auto_on && ae.last.is_some() && ae.error() < 0.03 {
            ae_stable_frames += 1;
        } else {
            ae_stable_frames = 0;
        }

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

        // Modo screenshot automático: espera o streaming assentar, os uploads terminarem, a luz não
        // resolvida acumular todas as montagens e (no automático) a exposição convergir.
        if let Some(path) = &args.screenshot {
            match shot_countdown {
                None => {
                    let unres_done = !prefs.unresolved || stats.unresolved_accum >= renderer.tuning().unresolved_accum_max;
                    let ae_done = !auto_on || ae_stable_frames >= 3;
                    let settled = streamer.is_settled() && stats.pending_upload_stars == 0 && unres_done && ae_done && frame_no > 5;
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
                        "quadro {frame_no}: {:.2} M estrelas carregadas, {:.2} M enviadas, {} blocos ({} na tela), {} próximas, m_branco {:.2}, m_lim {:.2} (pedido {:.2}), GPU {:.2} ms",
                        ss.stars_loaded as f64 * 1e-6,
                        ss.stars_submitted as f64 * 1e-6,
                        ss.chunks_loaded,
                        ss.chunks_drawn,
                        ss.near_stars,
                        m_white,
                        m_lim_eff,
                        m_lim,
                        stats.gpu_total_ms
                    );
                    if let Some(m) = ae.last.filter(|_| auto_on) {
                        println!(
                            "auto-exposição: quantil {:.4} média {:.5} correção {:+.2} stops",
                            m.quantile_log2.exp2(),
                            m.mean_log2.exp2(),
                            m.correction_stops
                        );
                    }
                    break 'main;
                }
                Some(n) => shot_countdown = Some(n - 1),
            }
        }
    }
    if !args.hidden {
        save_prefs(&path, &Prefs::merged_for_save(&file_prefs, &start_prefs, &prefs));
    }
    Ok(())
}
