//! HUD em egui: adaptador mínimo de entrada SDL3 → egui e o painel de informações/controles.

use sv_render::egui;
use sv_render::UiFrame;

pub struct Hud {
    pub ctx: egui::Context,
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
    start: std::time::Instant,
}

impl Hud {
    pub fn new() -> Self {
        Hud { ctx: egui::Context::default(), events: Vec::new(), pointer: egui::Pos2::ZERO, start: std::time::Instant::now() }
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
