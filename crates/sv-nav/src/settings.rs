/// Passo de exposição (mag) por toque de tecla.
pub const EXPOSURE_STEP_MAG: f64 = 0.25;
/// Exposição padrão: uma estrela de magnitude 3 deposita energia 1.0 (um pixel branco).
pub const DEFAULT_M_WHITE: f64 = 3.0;
/// Faixa permitida de `m_white` (o Sol visto de 1 AU tem V = −26.7).
pub const M_WHITE_MIN: f64 = -30.0;
pub const M_WHITE_MAX: f64 = 30.0;

/// Curva de tons aplicada na composição (ver DESIGN.md, "Composição").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Tonemap {
    /// Corte por canal em 1.0, como um sensor real (estrelas saturadas tendem ao branco).
    #[default]
    Clip,
    /// Compressão que preserva o matiz das estrelas saturadas.
    HuePreserving,
}

/// Balanço de branco.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WhiteBalance {
    /// Câmera "daylight": o Sol (5772 K) sai branco.
    #[default]
    SunWhite,
    /// sRGB/D65 puro: o Sol sai levemente amarelado.
    D65,
}

impl WhiteBalance {
    /// Temperatura do corpo negro que deve sair branco, no formato esperado por
    /// `sv_core::color::build_color_lut`: `Some(5772.0)` ou `None` (D65 puro).
    pub fn reference_k(self) -> Option<f64> {
        match self {
            WhiteBalance::SunWhite => Some(sv_core::stellar::TEFF_SUN),
            WhiteBalance::D65 => None,
        }
    }
}

/// Estado das opções de visualização (só estado + métodos de alternância; quem aplica é o app
/// e o renderer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewSettings {
    /// Exposição: magnitude aparente que deposita energia 1.0 (um pixel totalmente branco).
    /// MAIOR = mais luz captada (estrelas mais fracas aparecem).
    pub m_white: f64,
    /// Valor para o qual [`ViewSettings::reset_exposure`] volta.
    pub m_white_default: f64,
    pub motion_blur: bool,
    pub tonemap: Tonemap,
    pub white_balance: WhiteBalance,
    /// Extinção/avermelhamento pela poeira interestelar.
    pub dust: bool,
    pub hud_visible: bool,
}

impl Default for ViewSettings {
    fn default() -> Self {
        ViewSettings {
            m_white: DEFAULT_M_WHITE,
            m_white_default: DEFAULT_M_WHITE,
            motion_blur: false,
            tonemap: Tonemap::default(),
            white_balance: WhiteBalance::default(),
            dust: true,
            hud_visible: true,
        }
    }
}

impl ViewSettings {
    /// Muda a exposição em `steps` passos de 0.25 mag (positivo = mais luz). O resultado fica
    /// num múltiplo exato de 0.25, dentro de [`M_WHITE_MIN`]..=[`M_WHITE_MAX`].
    pub fn adjust_exposure(&mut self, steps: i32) {
        let current = if self.m_white.is_finite() { self.m_white } else { self.m_white_default };
        let quantized = (current / EXPOSURE_STEP_MAG).round() + steps as f64;
        self.m_white = (quantized * EXPOSURE_STEP_MAG).clamp(M_WHITE_MIN, M_WHITE_MAX);
    }

    /// Mais luz: `m_white` + 0.25.
    pub fn exposure_up(&mut self) {
        self.adjust_exposure(1);
    }

    /// Menos luz: `m_white` − 0.25.
    pub fn exposure_down(&mut self) {
        self.adjust_exposure(-1);
    }

    pub fn reset_exposure(&mut self) {
        self.m_white = self.m_white_default;
    }

    pub fn toggle_motion_blur(&mut self) {
        self.motion_blur = !self.motion_blur;
    }

    /// Alterna entre os modos de tonemap.
    pub fn cycle_tonemap(&mut self) {
        self.tonemap = match self.tonemap {
            Tonemap::Clip => Tonemap::HuePreserving,
            Tonemap::HuePreserving => Tonemap::Clip,
        };
    }

    /// Alterna Sol branco ↔ D65.
    pub fn toggle_white_balance(&mut self) {
        self.white_balance = match self.white_balance {
            WhiteBalance::SunWhite => WhiteBalance::D65,
            WhiteBalance::D65 => WhiteBalance::SunWhite,
        };
    }

    pub fn toggle_dust(&mut self) {
        self.dust = !self.dust;
    }

    pub fn toggle_hud(&mut self) {
        self.hud_visible = !self.hud_visible;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposure_steps_and_reset() {
        let mut v = ViewSettings::default();
        assert_eq!(v.m_white, DEFAULT_M_WHITE);
        v.exposure_up();
        assert_eq!(v.m_white, DEFAULT_M_WHITE + 0.25);
        for _ in 0..5 {
            v.exposure_down();
        }
        assert_eq!(v.m_white, DEFAULT_M_WHITE - 1.0);
        v.adjust_exposure(8);
        assert_eq!(v.m_white, DEFAULT_M_WHITE + 1.0);
        // sempre em múltiplos de 0.25, mesmo partindo de um valor quebrado
        v.m_white = 1.1;
        v.exposure_up();
        assert_eq!(v.m_white, 1.25);
        // limites
        v.adjust_exposure(10_000);
        assert_eq!(v.m_white, M_WHITE_MAX);
        v.adjust_exposure(i32::MIN);
        assert_eq!(v.m_white, M_WHITE_MIN);
        v.m_white = f64::NAN;
        v.exposure_up();
        assert_eq!(v.m_white, DEFAULT_M_WHITE + 0.25);
        v.reset_exposure();
        assert_eq!(v.m_white, DEFAULT_M_WHITE);
        // o app pode escolher outro padrão
        let mut custom = ViewSettings { m_white: 0.0, m_white_default: 0.0, ..ViewSettings::default() };
        custom.exposure_down();
        custom.reset_exposure();
        assert_eq!(custom.m_white, 0.0);
    }

    #[test]
    fn toggles() {
        let mut v = ViewSettings::default();
        let d = v;
        v.toggle_motion_blur();
        v.cycle_tonemap();
        v.toggle_white_balance();
        v.toggle_dust();
        v.toggle_hud();
        assert_eq!(
            (v.motion_blur, v.tonemap, v.white_balance, v.dust, v.hud_visible),
            (!d.motion_blur, Tonemap::HuePreserving, WhiteBalance::D65, !d.dust, !d.hud_visible)
        );
        v.toggle_motion_blur();
        v.cycle_tonemap();
        v.toggle_white_balance();
        v.toggle_dust();
        v.toggle_hud();
        assert_eq!(v, d);
        // compatível com sv_core::color::build_color_lut
        assert_eq!(WhiteBalance::SunWhite.reference_k(), sv_core::color::DEFAULT_WHITE_K);
        assert_eq!(WhiteBalance::D65.reference_k(), None);
    }
}
