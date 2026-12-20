//! Configurações persistentes do app: arquivo texto `chave = valor`, uma por linha, `#` comenta.
//! A leitura é tolerante: chaves desconhecidas e valores inválidos viram avisos e o valor padrão
//! fica. Quem decide onde o arquivo mora é o app.

use crate::autoexposure::AutoExposureConfig;
use crate::settings::{WhiteBalance, DEFAULT_M_WHITE};

/// Configurações salvas entre execuções.
#[derive(Clone, Debug, PartialEq)]
pub struct Prefs {
    /// Campo de visão vertical (graus).
    pub fov_deg: f64,
    /// Exposição manual (`m_white`).
    pub m_white: f64,
    pub motion_blur: bool,
    pub white_balance: WhiteBalance,
    /// "telescopio" ou "olho".
    pub instrument: String,
    pub dust: bool,
    pub unresolved: bool,
    /// "todas", "catalogo", "bayer" ou "nome".
    pub star_filter: String,
    /// Multiplicador do giro pelo mouse (1 = a estrela acompanha o cursor).
    pub mouse_sensitivity: f64,
    pub vsync: bool,
    pub fullscreen: bool,
    /// Escala da interface; 0 = automática (pela resolução e pela escala do monitor).
    pub ui_scale: f64,
    /// Mostrar o canto de desempenho (fps/CPU).
    pub show_perf: bool,
    /// Energia mínima por estrela (fração de um pixel branco).
    pub e_min: f64,
    /// Orçamento de estrelas carregadas (milhões).
    pub budget_m: f64,
    /// Constelações: figuras (linhas entre as estrelas), limites (regiões da IAU) e nomes.
    pub const_figures: bool,
    pub const_bounds: bool,
    pub const_names: bool,
    pub auto: AutoExposureConfig,
}

impl Default for Prefs {
    fn default() -> Self {
        Prefs {
            fov_deg: 60.0,
            m_white: DEFAULT_M_WHITE,
            motion_blur: true,
            white_balance: WhiteBalance::SunWhite,
            instrument: "telescopio".into(),
            dust: true,
            unresolved: true,
            star_filter: "todas".into(),
            mouse_sensitivity: 1.0,
            vsync: true,
            fullscreen: true,
            ui_scale: 0.0,
            show_perf: true,
            e_min: 2e-4,
            budget_m: 6.0,
            const_figures: false,
            const_bounds: false,
            const_names: true,
            auto: AutoExposureConfig::default(),
        }
    }
}

fn parse_bool(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "sim" | "s" | "on" | "yes" | "ligado" => Some(true),
        "0" | "false" | "nao" | "não" | "n" | "off" | "no" | "desligado" => Some(false),
        _ => None,
    }
}

fn b(v: bool) -> &'static str {
    if v {
        "1"
    } else {
        "0"
    }
}

impl Prefs {
    /// Lê o texto do arquivo. Devolve as configurações e os avisos (linha: problema).
    pub fn parse(text: &str) -> (Prefs, Vec<String>) {
        let mut p = Prefs::default();
        let mut warn = Vec::new();
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                warn.push(format!("linha {}: sem '=': {line}", n + 1));
                continue;
            };
            let (k, v) = (k.trim(), v.trim());
            let mut bad = false;
            {
                let mut num = |dst: &mut f64, lo: f64, hi: f64| match v.parse::<f64>() {
                    Ok(x) if x.is_finite() => *dst = x.clamp(lo, hi),
                    _ => bad = true,
                };
                match k {
                    "campo_de_visao" => num(&mut p.fov_deg, 5.0, 150.0),
                    "exposicao" => num(&mut p.m_white, crate::M_WHITE_MIN, crate::M_WHITE_MAX),
                    "sensibilidade_mouse" => num(&mut p.mouse_sensitivity, 0.05, 10.0),
                    "escala_interface" => num(&mut p.ui_scale, 0.0, 4.0),
                    "energia_minima" => num(&mut p.e_min, 1e-6, 1.0),
                    "orcamento_milhoes" => num(&mut p.budget_m, 0.1, 64.0),
                    "auto_min" => num(&mut p.auto.m_white_min, crate::M_WHITE_MIN, crate::M_WHITE_MAX),
                    "auto_max" => num(&mut p.auto.m_white_max, crate::M_WHITE_MIN, crate::M_WHITE_MAX),
                    "auto_compensacao" => num(&mut p.auto.bias_mag, -10.0, 10.0),
                    "auto_tempo_clarear" => num(&mut p.auto.tau_brighten_s, 0.0, 60.0),
                    "auto_tempo_escurecer" => num(&mut p.auto.tau_darken_s, 0.0, 60.0),
                    _ => {}
                }
            }
            let mut flag = |dst: &mut bool| match parse_bool(v) {
                Some(x) => *dst = x,
                None => bad = true,
            };
            match k {
                "campo_de_visao" | "exposicao" | "sensibilidade_mouse" | "escala_interface" | "energia_minima"
                | "orcamento_milhoes" | "auto_min" | "auto_max" | "auto_compensacao" | "auto_tempo_clarear"
                | "auto_tempo_escurecer" => {}
                "motion_blur" => flag(&mut p.motion_blur),
                "poeira" => flag(&mut p.dust),
                "luz_nao_resolvida" => flag(&mut p.unresolved),
                "vsync" => flag(&mut p.vsync),
                "tela_cheia" => flag(&mut p.fullscreen),
                "mostrar_desempenho" => flag(&mut p.show_perf),
                "exposicao_automatica" => flag(&mut p.auto.enabled),
                "constelacoes_figuras" => flag(&mut p.const_figures),
                "constelacoes_limites" => flag(&mut p.const_bounds),
                "constelacoes_nomes" => flag(&mut p.const_names),
                "cor" => match v {
                    "espaco" | "espaço" => p.white_balance = WhiteBalance::SunWhite,
                    "terra" => p.white_balance = WhiteBalance::D65,
                    _ => bad = true,
                },
                "instrumento" => match v {
                    "telescopio" | "olho" => p.instrument = v.to_owned(),
                    _ => bad = true,
                },
                "estrelas" => match v {
                    "todas" | "catalogo" | "bayer" | "nome" => p.star_filter = v.to_owned(),
                    _ => bad = true,
                },
                _ => warn.push(format!("linha {}: chave desconhecida '{k}'", n + 1)),
            }
            if bad {
                warn.push(format!("linha {}: valor inválido para '{k}': {v}", n + 1));
            }
        }
        (p, warn)
    }

    /// Texto do arquivo.
    pub fn to_text(&self) -> String {
        let cor = match self.white_balance {
            WhiteBalance::SunWhite => "espaco",
            WhiteBalance::D65 => "terra",
        };
        format!(
            "# spaceviewer: configurações (chave = valor). Apague o arquivo para voltar aos padrões.\n\
             campo_de_visao = {}\n\
             exposicao = {}\n\
             motion_blur = {}\n\
             cor = {cor}\n\
             instrumento = {}\n\
             poeira = {}\n\
             luz_nao_resolvida = {}\n\
             estrelas = {}\n\
             sensibilidade_mouse = {}\n\
             vsync = {}\n\
             tela_cheia = {}\n\
             escala_interface = {}\n\
             mostrar_desempenho = {}\n\
             energia_minima = {:e}\n\
             orcamento_milhoes = {}\n\
             exposicao_automatica = {}\n\
             auto_min = {}\n\
             auto_max = {}\n\
             auto_compensacao = {}\n\
             auto_tempo_clarear = {}\n\
             auto_tempo_escurecer = {}\n\
             constelacoes_figuras = {}\n\
             constelacoes_limites = {}\n\
             constelacoes_nomes = {}\n",
            self.fov_deg,
            self.m_white,
            b(self.motion_blur),
            self.instrument,
            b(self.dust),
            b(self.unresolved),
            self.star_filter,
            self.mouse_sensitivity,
            b(self.vsync),
            b(self.fullscreen),
            self.ui_scale,
            b(self.show_perf),
            self.e_min,
            self.budget_m,
            b(self.auto.enabled),
            self.auto.m_white_min,
            self.auto.m_white_max,
            self.auto.bias_mag,
            self.auto.tau_brighten_s,
            self.auto.tau_darken_s,
            b(self.const_figures),
            b(self.const_bounds),
            b(self.const_names),
        )
    }
}

impl Prefs {
    /// O que gravar no disco ao fim de uma sessão que começou do arquivo `file`, com valores
    /// iniciais `start` (o arquivo com as opções da linha de comando aplicadas) e terminou em
    /// `now`: cada opção que o usuário não mexeu (`now == start`) fica como estava no arquivo,
    /// então opções da linha de comando valem só para aquela execução.
    pub fn merged_for_save(file: &Prefs, start: &Prefs, now: &Prefs) -> Prefs {
        let (f, s, n) = (file.to_text(), start.to_text(), now.to_text());
        let mut out = String::new();
        for ((fl, sl), nl) in f.lines().zip(s.lines()).zip(n.lines()) {
            out.push_str(if nl == sl { fl } else { nl });
            out.push('\n');
        }
        Prefs::parse(&out).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_overrides_are_not_saved() {
        let file = Prefs { fov_deg: 50.0, ..Prefs::default() };
        let start = Prefs { fov_deg: 30.0, motion_blur: false, ..file.clone() }; // --fov 30 --no-motion-blur
        let now = Prefs { motion_blur: false, dust: false, ..start.clone() }; // usuário desligou a poeira
        let saved = Prefs::merged_for_save(&file, &start, &now);
        assert_eq!(saved.fov_deg, 50.0);
        assert!(saved.motion_blur);
        assert!(!saved.dust);
        // mexeu no que veio da linha de comando: vale o novo
        let now = Prefs { fov_deg: 75.0, ..start.clone() };
        assert_eq!(Prefs::merged_for_save(&file, &start, &now).fov_deg, 75.0);
    }

    #[test]
    fn round_trip() {
        let mut p = Prefs::default();
        p.fov_deg = 42.5;
        p.m_white = -1.25;
        p.motion_blur = false;
        p.white_balance = WhiteBalance::D65;
        p.instrument = "olho".into();
        p.star_filter = "bayer".into();
        p.e_min = 3.5e-5;
        p.auto.enabled = true;
        p.auto.bias_mag = -0.75;
        p.auto.tau_brighten_s = 1.5;
        p.const_figures = true;
        p.const_names = false;
        let (q, warn) = Prefs::parse(&p.to_text());
        assert!(warn.is_empty(), "{warn:?}");
        assert_eq!(p, q);
        let (d, warn) = Prefs::parse(&Prefs::default().to_text());
        assert!(warn.is_empty());
        assert_eq!(d, Prefs::default());
    }

    #[test]
    fn tolerant_parsing() {
        let text = "\n# comentário\n  campo_de_visao=  75 # fim de linha\nmotion_blur = não\nlixo\nchave_nova = 3\n\
                    exposicao = abc\ncor = terra\ninstrumento = binoculo\nauto_max = 1e9\n";
        let (p, warn) = Prefs::parse(text);
        assert_eq!(p.fov_deg, 75.0);
        assert!(!p.motion_blur);
        assert_eq!(p.white_balance, WhiteBalance::D65);
        assert_eq!(p.m_white, DEFAULT_M_WHITE);
        assert_eq!(p.instrument, "telescopio");
        assert_eq!(p.auto.m_white_max, crate::M_WHITE_MAX);
        assert_eq!(warn.len(), 4, "{warn:?}"); // lixo, chave_nova, exposicao, instrumento
        // arquivo vazio = padrões
        assert_eq!(Prefs::parse("").0, Prefs::default());
    }

    #[test]
    fn defaults_match_request() {
        let p = Prefs::default();
        assert!(p.motion_blur && p.fullscreen && !p.auto.enabled);
        assert_eq!(p.white_balance, WhiteBalance::SunWhite);
    }
}
