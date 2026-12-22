//! HUD em egui: adaptador mínimo de entrada SDL3 → egui e o painel de informações/controles.

use std::sync::Arc;

use sv_render::egui;
use sv_render::UiFrame;

/// Arquivos de fonte do sistema: (normal, semibold, símbolos).
#[cfg(target_os = "macos")]
fn system_font_files() -> [std::path::PathBuf; 3] {
    let sup = std::path::Path::new("/System/Library/Fonts/Supplemental");
    [sup.join("Arial.ttf"), sup.join("Arial Bold.ttf"), sup.join("Arial Unicode.ttf")]
}

#[cfg(not(target_os = "macos"))]
fn system_font_files() -> [std::path::PathBuf; 3] {
    let dir = std::env::var_os("WINDIR").map(std::path::PathBuf::from).unwrap_or_else(|| "C:\\Windows".into()).join("Fonts");
    [dir.join("segoeui.ttf"), dir.join("seguisb.ttf"), dir.join("seguisym.ttf")]
}

/// Fontes: Segoe UI (e Semibold, e Segoe UI Symbol para ☉ e afins) no Windows, Arial (Bold, Unicode)
/// no macOS, quando instaladas; senão as do egui. A família "semibold" sempre existe.
fn install_fonts(ctx: &egui::Context) {
    use egui::{FontData, FontDefinitions, FontFamily};
    let mut fonts = FontDefinitions::default();
    let [f_regular, f_semibold, f_symbols] = system_font_files();
    let mut load = |key: &str, file: &std::path::Path| -> bool {
        match std::fs::read(file) {
            Ok(d) => {
                fonts.font_data.insert(key.to_owned(), Arc::new(FontData::from_owned(d)));
                true
            }
            Err(_) => false,
        }
    };
    let regular = load("segoe", &f_regular);
    let semibold = load("segoe_sb", &f_semibold);
    let symbols = load("segoe_sym", &f_symbols);
    let base = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let mut prop = base.clone();
    if regular {
        prop.insert(0, "segoe".into());
    }
    let mut sb = base;
    if semibold {
        sb.insert(0, "segoe_sb".into());
    } else if regular {
        sb.insert(0, "segoe".into());
    }
    if symbols {
        prop.push("segoe_sym".into());
        sb.push("segoe_sym".into());
        fonts.families.entry(FontFamily::Monospace).or_default().push("segoe_sym".into());
    }
    fonts.families.insert(FontFamily::Proportional, prop);
    fonts.families.insert(FontFamily::Name("semibold".into()), sb);
    ctx.set_fonts(fonts);
}

/// Tema escuro, translúcido e com texto um pouco maior que o padrão.
fn install_style(ctx: &egui::Context) {
    use egui::{Color32, FontFamily, FontId, TextStyle};
    ctx.set_theme(egui::Theme::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |s| {
        s.visuals = egui::Visuals::dark();
        s.visuals.window_fill = Color32::from_rgba_premultiplied(16, 18, 25, 235);
        s.visuals.panel_fill = s.visuals.window_fill;
        s.visuals.window_stroke = egui::Stroke::new(1.0, Color32::from_white_alpha(28));
        s.visuals.window_corner_radius = 8.0.into();
        s.visuals.override_text_color = Some(Color32::from_rgb(225, 228, 235));
        s.visuals.selection.bg_fill = Color32::from_rgb(52, 92, 150);
        s.spacing.item_spacing = egui::vec2(8.0, 5.0);
        s.spacing.button_padding = egui::vec2(8.0, 3.0);
        s.spacing.window_margin = egui::Margin::same(12);
        s.text_styles = [
            (TextStyle::Heading, FontId::new(19.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(14.0, FontFamily::Proportional)),
            (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(12.5, FontFamily::Monospace)),
        ]
        .into();
    });
}

pub struct Hud {
    pub ctx: egui::Context,
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
    start: std::time::Instant,
}

impl Hud {
    pub fn new() -> Self {
        let ctx = egui::Context::default();
        install_fonts(&ctx);
        install_style(&ctx);
        Hud { ctx, events: Vec::new(), pointer: egui::Pos2::ZERO, start: std::time::Instant::now() }
    }

    /// Segundos desde a criação (o relógio do egui).
    pub fn time(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// O ponteiro está sobre um painel do egui (ou sendo usado por ele)?
    pub fn wants_pointer(&self) -> bool {
        self.ctx.egui_wants_pointer_input() || self.ctx.is_pointer_over_egui()
    }

    /// Posição do mouse em pontos do egui.
    pub fn pointer_moved(&mut self, x: f32, y: f32) {
        self.pointer = egui::pos2(x, y);
        self.events.push(egui::Event::PointerMoved(self.pointer));
    }

    pub fn pointer_button(&mut self, button: egui::PointerButton, pressed: bool) {
        self.events.push(egui::Event::PointerButton {
            pos: self.pointer,
            button,
            pressed,
            modifiers: egui::Modifiers::default(),
        });
    }

    pub fn pointer_gone(&mut self) {
        self.events.push(egui::Event::PointerGone);
    }

    pub fn wheel(&mut self, dx: f32, dy: f32) {
        self.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(dx, dy),
            phase: egui::TouchPhase::Move,
            modifiers: egui::Modifiers::default(),
        });
    }

    /// Roda um quadro de UI. `size_px` é o tamanho do alvo em pixels.
    pub fn run(&mut self, size_px: (u32, u32), pixels_per_point: f32, build: impl FnMut(&mut egui::Ui)) -> UiFrame {
        let ppp = pixels_per_point.max(0.25);
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(size_px.0 as f32 / ppp, size_px.1 as f32 / ppp),
            )),
            time: Some(self.start.elapsed().as_secs_f64()),
            events: std::mem::take(&mut self.events),
            ..Default::default()
        };
        if let Some(vp) = input.viewports.get_mut(&input.viewport_id) {
            vp.native_pixels_per_point = Some(ppp);
        }
        self.ctx.set_pixels_per_point(ppp);
        let out = self.ctx.run_ui(input, build);
        UiFrame {
            primitives: self.ctx.tessellate(out.shapes, out.pixels_per_point),
            textures_delta: out.textures_delta,
            pixels_per_point: out.pixels_per_point,
        }
    }
}
