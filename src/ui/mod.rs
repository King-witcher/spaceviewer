//! Interface do jogo (egui): velocidade no rodapé, desempenho num canto, filtro de estrelas no
//! outro, ficha da estrela selecionada, menu de configurações (Esc), ajuda (F1) e painel técnico
//! (F3). Tudo aqui só desenha e edita estado; quem aplica as mudanças é o laço principal.

pub mod constellations;
pub mod star_info;

use sv_nav::{format_speed, Prefs, WhiteBalance};
use sv_render::egui::{self, Align2, Color32, FontFamily, FontId, Id, Pos2, RichText, Stroke, Vec2};

use crate::perf::{Perf, Series};
use crate::streamer::StarFilter;
use star_info::StarInfo;

/// Estado da interface entre quadros.
pub struct UiState {
    pub help: bool,
    pub settings: bool,
    pub debug: bool,
    /// F2: esconde tudo (para fotos limpas).
    pub hidden: bool,
    toast: Option<(String, f64)>,
    /// Base (em pontos) do canto de desempenho no último quadro, para encaixar a ficha abaixo.
    perf_bottom: f32,
    /// Até quando mostrar a dica "F1 ajuda · Esc configurações".
    pub hint_until: f64,
}

impl UiState {
    pub fn new() -> Self {
        UiState { help: false, settings: false, debug: false, hidden: false, toast: None, perf_bottom: 0.0, hint_until: 20.0 }
    }

    /// Mensagem curta acima da velocidade (some sozinha).
    pub fn toast(&mut self, now: f64, msg: impl Into<String>) {
        self.toast = Some((msg.into(), now));
    }

    /// Algum painel modal aberto (a navegação fica pausada e o mouse livre)?
    pub fn modal_open(&self) -> bool {
        self.settings
    }
}

/// Dados do quadro para a interface.
pub struct FrameInfo<'a> {
    pub time: f64,
    pub speed_target: f64,
    pub speed_now: f64,
    pub auto_speed: bool,
    pub autopilot: bool,
    pub perf: &'a Perf,
    /// Posição na tela (pontos) e nome da estrela selecionada.
    pub marker: Option<(Pos2, String)>,
    pub star: Option<&'a StarInfo>,
    pub debug_lines: &'a [String],
    pub filter: StarFilter,
    /// Exposição em uso (`m_white`, com a compensação).
    pub m_white_now: f64,
    pub screen_pts: Vec2,
    /// Constelações a desenhar (com as figuras ou os limites ligados).
    pub sky: Option<constellations::Overlay<'a>>,
}

/// Pedidos da interface ao laço principal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UiAction {
    Quit,
    Deselect,
    SetFilter(StarFilter),
    ResetPrefs,
    ResetExposure,
}

const WHITE: Color32 = Color32::from_rgb(245, 246, 250);
const DIM: Color32 = Color32::from_rgb(160, 166, 180);
const PANEL: Color32 = Color32::from_rgba_premultiplied(12, 14, 20, 200);
const CPU_COL: Color32 = Color32::from_rgb(255, 170, 70);
const GPU_COL: Color32 = Color32::from_rgb(90, 200, 255);
const MARK_COL: Color32 = Color32::from_rgb(110, 230, 160);

/// Fonte semibold (Segoe UI Semibold, se instalada).
pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semibold".into()))
}

/// Texto branco com contorno escuro (legível sobre a Via Láctea).
pub(crate) fn outlined(painter: &egui::Painter, pos: Pos2, align: Align2, text: &str, font: FontId, color: Color32) -> egui::Rect {
    let shadow = Color32::from_black_alpha(((color.a() as f32) * 0.8) as u8);
    let soft = Color32::from_black_alpha(((color.a() as f32) * 0.35) as u8);
    for (dx, dy) in [(0.0, 2.0), (1.5, 1.5), (-1.5, 1.5)] {
        painter.text(pos + Vec2::new(dx, dy), align, text, font.clone(), soft);
    }
    for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-0.7, -0.7), (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7)] {
        painter.text(pos + Vec2::new(dx, dy), align, text, font.clone(), shadow);
    }
    painter.text(pos, align, text, font, color)
}

fn panel_frame() -> egui::Frame {
    egui::Frame::new().fill(PANEL).corner_radius(6.0).inner_margin(egui::Margin::symmetric(10, 7))
}

/// Desenha a interface do quadro. Edita `prefs` diretamente (o laço compara e aplica).
pub fn draw(ui: &mut egui::Ui, st: &mut UiState, f: &FrameInfo, prefs: &mut Prefs) -> Vec<UiAction> {
    let ctx = ui.ctx().clone();
    let mut actions = Vec::new();
    if st.hidden {
        return actions;
    }
    let hud = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, Id::new("hud")));

    if let Some(o) = &f.sky {
        constellations::draw(&hud, o);
    }

    // Marcador da estrela selecionada.
    if let Some((p, name)) = &f.marker {
        hud.circle_stroke(*p, 10.0, Stroke::new(1.5, Color32::from_black_alpha(160)));
        hud.circle_stroke(*p, 10.0, Stroke::new(1.0, MARK_COL));
        outlined(&hud, *p + Vec2::new(15.0, 0.0), Align2::LEFT_CENTER, name, FontId::proportional(13.0), MARK_COL);
    }

    speed_readout(&hud, st, f);
    if f.time < st.hint_until {
        let a = ((st.hint_until - f.time) / 3.0).clamp(0.0, 1.0);
        let col = Color32::from_white_alpha((170.0 * a) as u8);
        outlined(&hud, Pos2::new(12.0, f.screen_pts.y - 10.0), Align2::LEFT_BOTTOM, "F1 ajuda  ·  Esc configurações", FontId::proportional(13.0), col);
    }

    // Canto superior esquerdo: quais estrelas aparecem e as constelações.
    let filter_rect = egui::Area::new(Id::new("filtro")).anchor(Align2::LEFT_TOP, [10.0, 10.0]).order(egui::Order::Middle).show(&ctx, |ui| {
        panel_frame().show(ui, |ui| {
            egui::Grid::new("filtro_grade").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                ui.label(RichText::new("Estrelas").color(DIM)).on_hover_text("Quais estrelas são desenhadas (tecla N alterna).");
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (opt, tip) in [
                        (StarFilter::All, "Galáxia completa: catálogo HYG perto do Sol e estrelas procedurais no resto."),
                        (StarFilter::Catalog, "Só as estrelas reais do catálogo HYG (~120 mil)."),
                        (StarFilter::Designated, "Só estrelas com designação Bayer/Flamsteed (α CMa, 61 Cyg…) ou nome próprio."),
                        (StarFilter::Named, "Só estrelas com nome próprio (Sirius, Vega…)."),
                    ] {
                        let r = ui.selectable_label(f.filter == opt, opt.label()).on_hover_text(tip);
                        if r.clicked() && f.filter != opt {
                            actions.push(UiAction::SetFilter(opt));
                        }
                    }
                });
                ui.end_row();
                ui.label(RichText::new("Constelações").color(DIM))
                    .on_hover_text("As 88 constelações da IAU. Passe o mouse no céu para destacar uma.");
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    ui.toggle_value(&mut prefs.const_figures, "Figuras")
                        .on_hover_text("Linhas entre as estrelas de cada constelação (tecla L). Ligam as posições reais: longe do Sol a figura se deforma.");
                    ui.toggle_value(&mut prefs.const_bounds, "Limites")
                        .on_hover_text("Fronteiras oficiais (IAU) da região de cada constelação no céu visto da Terra (tecla K).");
                    ui.add_enabled_ui(prefs.const_figures || prefs.const_bounds, |ui| {
                        ui.toggle_value(&mut prefs.const_names, "Nomes").on_hover_text("Nome de cada constelação.");
                    });
                });
                ui.end_row();
            });
        });
    });
    let filter_bottom = filter_rect.response.rect.bottom();

    // Canto superior direito: desempenho.
    st.perf_bottom = 0.0;
    if prefs.show_perf {
        let r = egui::Area::new(Id::new("desempenho"))
            .anchor(Align2::RIGHT_TOP, [-10.0, 10.0])
            .order(egui::Order::Middle)
            .interactable(false)
            .show(&ctx, |ui| perf_corner(ui, f.perf));
        st.perf_bottom = r.response.rect.bottom();
    }

    // Ficha da estrela selecionada, no canto direito.
    if let Some(info) = f.star {
        let mut open = true;
        egui::Window::new(RichText::new(&info.title).font(semibold(17.0)).color(WHITE))
            .id(Id::new("ficha_estrela"))
            .anchor(Align2::RIGHT_TOP, [-10.0, st.perf_bottom.max(0.0) + 10.0])
            .collapsible(false)
            .resizable(false)
            .open(&mut open)
            .min_width(300.0)
            .show(&ctx, |ui| star_rows(ui, info));
        if !open {
            actions.push(UiAction::Deselect);
        }
    }

    if st.debug {
        egui::Area::new(Id::new("tecnico")).anchor(Align2::LEFT_TOP, [10.0, filter_bottom + 8.0]).order(egui::Order::Middle).interactable(false).show(&ctx, |ui| {
            panel_frame().show(ui, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.label(RichText::new("Técnico (F3)").color(DIM).small());
                for l in f.debug_lines {
                    ui.label(RichText::new(l).monospace().size(12.0).color(WHITE));
                }
            });
        });
    }

    if st.help {
        help_window(&ctx, st);
    }
    if st.settings {
        settings_modal(&ctx, st, f, prefs, &mut actions);
    }
    actions
}

fn speed_readout(hud: &egui::Painter, st: &mut UiState, f: &FrameInfo) {
    let bottom = f.screen_pts.y - 18.0;
    let cx = 0.5 * f.screen_pts.x;
    // linha pequena embaixo: velocidade atual e modos
    let mut sub = format!("atual {}", format_speed(f.speed_now));
    if f.autopilot {
        sub.push_str("  ·  piloto automático");
    } else if f.auto_speed {
        sub.push_str("  ·  velocidade automática");
    }
    let r = outlined(hud, Pos2::new(cx, bottom), Align2::CENTER_BOTTOM, &sub, FontId::proportional(13.0), Color32::from_white_alpha(190));
    let r = outlined(hud, Pos2::new(cx, r.top() - 2.0), Align2::CENTER_BOTTOM, &format_speed(f.speed_target), semibold(24.0), WHITE);
    if let Some((msg, t0)) = &st.toast {
        let age = f.time - t0;
        if age > 2.2 {
            st.toast = None;
        } else {
            let a = (1.0 - ((age - 1.6) / 0.6).clamp(0.0, 1.0)) as f32;
            outlined(hud, Pos2::new(cx, r.top() - 12.0), Align2::CENTER_BOTTOM, msg, FontId::proportional(15.0), Color32::from_white_alpha((235.0 * a) as u8));
        }
    }
}

fn sparkline(ui: &mut egui::Ui, size: Vec2, series: &[(&Series, Color32)], scale_min: f32) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 2.0, Color32::from_black_alpha(90));
    let top = series.iter().map(|(s, _)| s.max()).fold(scale_min, f32::max) * 1.1;
    for (s, col) in series {
        let n = s.0.len();
        if n < 2 {
            continue;
        }
        let dx = rect.width() / (crate::perf::HISTORY - 1) as f32;
        let x0 = rect.right() - dx * (n - 1) as f32;
        let pts: Vec<Pos2> = s.0.iter().enumerate().map(|(i, &v)| Pos2::new(x0 + dx * i as f32, rect.bottom() - (v / top).clamp(0.0, 1.0) * rect.height())).collect();
        p.add(egui::Shape::line(pts, Stroke::new(1.2, *col)));
    }
}

fn perf_corner(ui: &mut egui::Ui, perf: &Perf) {
    panel_frame().show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        let w = 170.0;
        ui.set_width(w);
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("{:.0} fps", perf.fps)).font(semibold(15.0)).color(WHITE));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{:.1} ms", perf.frame_ms.last())).size(12.0).color(DIM));
            });
        });
        sparkline(ui, Vec2::new(w, 26.0), &[(&perf.gpu_ms, GPU_COL), (&perf.cpu_ms, CPU_COL)], 8.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("CPU {:.1} ms", perf.cpu_ms.last())).size(11.5).color(CPU_COL));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("GPU {:.1} ms", perf.gpu_ms.last())).size(11.5).color(GPU_COL));
            });
        });
        if perf.has_cpu_pct() {
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("processo {:.0}% CPU", perf.cpu_pct.last())).size(11.5).color(DIM));
            });
            sparkline(ui, Vec2::new(w, 16.0), &[(&perf.cpu_pct, Color32::from_rgb(200, 200, 210))], 25.0);
        }
    });
}

fn star_rows(ui: &mut egui::Ui, info: &StarInfo) {
    egui::Grid::new("ficha_grade").num_columns(2).spacing([14.0, 3.0]).show(ui, |ui| {
        for (i, (k, v)) in info.rows.iter().enumerate() {
            ui.label(RichText::new(k).color(DIM));
            if i == info.swatch_row {
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(26.0, 13.0), egui::Sense::hover());
                    let [r, g, b] = info.swatch;
                    ui.painter().rect_filled(rect, 3.0, Color32::from_rgb(r, g, b));
                    ui.painter().rect_stroke(rect, 3.0, Stroke::new(1.0, Color32::from_white_alpha(60)), egui::StrokeKind::Outside);
                    ui.label(RichText::new(v).color(WHITE));
                });
            } else {
                ui.label(RichText::new(v).color(WHITE));
            }
            ui.end_row();
        }
    });
    ui.add_space(4.0);
    ui.label(RichText::new("G voar até ela  ·  C centralizar  ·  Backspace desmarcar").size(11.5).color(DIM));
}

const HELP: &[(&str, &str)] = &[
    ("W / S", "frente / trás"),
    ("A / D", "esquerda / direita"),
    ("R / F", "cima / baixo"),
    ("Q / E", "rolar"),
    ("arrastar (botão esquerdo)", "olhar em volta"),
    ("roda do mouse", "velocidade (×1.5 por passo)"),
    ("Shift / Espaço / X", "×10 / frear / parar"),
    ("V", "velocidade automática"),
    ("clique", "selecionar estrela"),
    ("G / C / Backspace", "voar até a estrela / centralizar / desmarcar"),
    ("H", "voltar para perto do Sol"),
    ("[  ]  \\", "exposição −/+ / padrão (no automático: compensação)"),
    ("M / B", "motion blur / cor vista do espaço ⇄ da Terra"),
    ("P / U", "poeira / luz não resolvida"),
    ("I", "instrumento: Hubble ⇄ olho"),
    ("N", "quais estrelas aparecem"),
    ("L / K", "constelações: figuras / limites (regiões)"),
    ("Esc", "configurações"),
    ("F1 / F2 / F3", "esta ajuda / esconder a interface / painel técnico"),
    ("F11 / F12", "tela cheia / foto em screenshots/"),
];

fn help_window(ctx: &egui::Context, st: &mut UiState) {
    let mut open = true;
    egui::Window::new(RichText::new("Controles").font(semibold(18.0)))
        .id(Id::new("ajuda"))
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
        .collapsible(false)
        .resizable(false)
        .open(&mut open)
        .show(ctx, |ui| {
            egui::Grid::new("ajuda_grade").num_columns(2).spacing([24.0, 5.0]).striped(true).show(ui, |ui| {
                for (k, v) in HELP {
                    ui.label(RichText::new(*k).font(semibold(14.0)).color(WHITE));
                    ui.label(RichText::new(*v).color(Color32::from_rgb(215, 218, 226)));
                    ui.end_row();
                }
            });
            ui.add_space(6.0);
            ui.label(RichText::new("F1, Esc ou × fecha").small().color(DIM));
        });
    if !open {
        st.help = false;
    }
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(title).font(semibold(15.0)).color(WHITE));
    ui.add_space(2.0);
}

fn settings_modal(ctx: &egui::Context, st: &mut UiState, f: &FrameInfo, p: &mut Prefs, actions: &mut Vec<UiAction>) {
    let max_h = (f.screen_pts.y - 120.0).max(240.0);
    let resp = egui::Modal::new(Id::new("configuracoes")).backdrop_color(Color32::from_black_alpha(150)).show(ctx, |ui| {
        ui.set_width(460.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Configurações").font(semibold(20.0)).color(WHITE));
        });
        ui.separator();
        egui::ScrollArea::vertical().max_height(max_h).show(ui, |ui| {
            ui.spacing_mut().slider_width = 220.0;
            section(ui, "Imagem");
            egui::Grid::new("cfg_imagem").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                ui.label("Campo de visão");
                ui.add(egui::Slider::new(&mut p.fov_deg, 10.0..=120.0).suffix("°").fixed_decimals(0))
                    .on_hover_text("Ângulo vertical da tela. Fechar o campo aproxima (zoom) sem mudar o brilho do céu.");
                ui.end_row();
                ui.label("Instrumento");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut p.instrument, "telescopio".to_owned(), "Hubble fiel")
                        .on_hover_text("Difração de um telescópio espacial: quatro picos e anéis de Airy.");
                    ui.radio_value(&mut p.instrument, "olho".to_owned(), "Olho fiel")
                        .on_hover_text("Ofuscamento do olho humano: agulhas radiais finas e halo.");
                });
                ui.end_row();
                ui.label("Cor");
                ui.vertical(|ui| {
                    for wb in [WhiteBalance::SunWhite, WhiteBalance::D65] {
                        ui.radio_value(&mut p.white_balance, wb, wb.label()).on_hover_text(wb.description());
                    }
                });
                ui.end_row();
                ui.label("Efeitos");
                ui.vertical(|ui| {
                    ui.checkbox(&mut p.motion_blur, "Motion blur").on_hover_text("Rastro das estrelas durante o tempo de exposição de cada quadro.");
                    ui.checkbox(&mut p.dust, "Poeira interestelar").on_hover_text("Extinção e avermelhamento pela poeira da galáxia.");
                    ui.checkbox(&mut p.unresolved, "Luz não resolvida")
                        .on_hover_text("Brilho difuso das estrelas fracas demais para aparecer uma a uma (a faixa da Via Láctea).");
                });
                ui.end_row();
            });

            section(ui, "Exposição");
            egui::Grid::new("cfg_exposicao").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                ui.label("Automática");
                ui.checkbox(&mut p.auto.enabled, "adaptar à luz para onde se olha")
                    .on_hover_text("Como o olho: escurece rápido diante de muita luz e clareia devagar no escuro.");
                ui.end_row();
                if p.auto.enabled {
                    ui.label("Compensação");
                    ui.add(egui::Slider::new(&mut p.auto.bias_mag, -5.0..=5.0).step_by(0.25).suffix(" mag"))
                        .on_hover_text("Deslocamento sobre o automático (teclas [ e ]). Positivo = mais claro.");
                    ui.end_row();
                    ui.label("Mais escuro possível");
                    ui.add(egui::Slider::new(&mut p.auto.m_white_min, -20.0..=10.0).step_by(0.5).prefix("m "))
                        .on_hover_text("Limite para escurecer. Estrelas muito próximas continuam ofuscantes, como devem.");
                    ui.end_row();
                    ui.label("Mais claro possível");
                    ui.add(egui::Slider::new(&mut p.auto.m_white_max, -10.0..=20.0).step_by(0.5).prefix("m "))
                        .on_hover_text("Limite para clarear, para o céu escuro não virar só ruído.");
                    ui.end_row();
                    ui.label("Tempo para clarear");
                    ui.add(egui::Slider::new(&mut p.auto.tau_brighten_s, 0.1..=10.0).logarithmic(true).suffix(" s"));
                    ui.end_row();
                    ui.label("Tempo para escurecer");
                    ui.add(egui::Slider::new(&mut p.auto.tau_darken_s, 0.1..=10.0).logarithmic(true).suffix(" s"));
                    ui.end_row();
                    ui.label("");
                    ui.label(RichText::new(format!("em uso: m {:.2}", f.m_white_now)).color(DIM));
                    ui.end_row();
                } else {
                    ui.label("Manual");
                    ui.horizontal(|ui| {
                        ui.add(egui::Slider::new(&mut p.m_white, -15.0..=20.0).step_by(0.25).prefix("m "))
                            .on_hover_text("Magnitude que satura um pixel. Maior = imagem mais clara (teclas [ e ]).");
                        if ui.small_button("padrão").clicked() {
                            actions.push(UiAction::ResetExposure);
                        }
                    });
                    ui.end_row();
                }
                if p.auto.m_white_min > p.auto.m_white_max {
                    std::mem::swap(&mut p.auto.m_white_min, &mut p.auto.m_white_max);
                }
            });

            section(ui, "Controles e tela");
            egui::Grid::new("cfg_tela").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                ui.label("Sensibilidade do mouse");
                ui.add(egui::Slider::new(&mut p.mouse_sensitivity, 0.2..=5.0).logarithmic(true).fixed_decimals(2))
                    .on_hover_text("1 = o céu acompanha o cursor exatamente.");
                ui.end_row();
                ui.label("Tela");
                ui.vertical(|ui| {
                    ui.checkbox(&mut p.fullscreen, "Tela cheia (F11)");
                    ui.checkbox(&mut p.vsync, "Sincronia vertical (vale ao reiniciar)");
                    ui.checkbox(&mut p.show_perf, "Mostrar fps e uso de CPU");
                });
                ui.end_row();
                ui.label("Escala da interface");
                ui.horizontal(|ui| {
                    let mut auto = p.ui_scale <= 0.0;
                    if ui.checkbox(&mut auto, "automática").changed() {
                        p.ui_scale = if auto { 0.0 } else { 1.0 };
                    }
                    if !auto {
                        ui.add(egui::Slider::new(&mut p.ui_scale, 0.75..=2.5).step_by(0.05));
                    }
                });
                ui.end_row();
            });

            ui.add_space(6.0);
            egui::CollapsingHeader::new(RichText::new("Avançado").font(semibold(15.0))).default_open(false).show(ui, |ui| {
                egui::Grid::new("cfg_avancado").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
                    ui.label("Energia mínima por estrela");
                    ui.add(egui::Slider::new(&mut p.e_min, 2e-5..=1e-2).logarithmic(true))
                        .on_hover_text("Fração de um pixel branco abaixo da qual uma estrela não é desenhada sozinha e vira luz difusa. Menor = mais estrelas individuais, mais lento.");
                    ui.end_row();
                    ui.label("Orçamento de estrelas");
                    ui.add(egui::Slider::new(&mut p.budget_m, 0.5..=24.0).suffix(" milhões"))
                        .on_hover_text("Máximo de estrelas carregadas na GPU. Se faltar, o corte por estrela sobe sozinho.");
                    ui.end_row();
                });
            });
        });
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Restaurar padrões").clicked() {
                actions.push(UiAction::ResetPrefs);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(RichText::new("  Sair  ").color(Color32::from_rgb(255, 140, 130))).clicked() {
                    actions.push(UiAction::Quit);
                }
                if ui.button(RichText::new("  Voltar  ").strong()).clicked() {
                    st.settings = false;
                }
                ui.label(RichText::new("Esc volta").small().color(DIM));
            });
        });
    });
    if resp.should_close() {
        st.settings = false;
    }
}
