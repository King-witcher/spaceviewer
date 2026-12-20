//! Exposição automática: adapta `m_white` à luz que chega à câmera, como o olho (ou o modo
//! automático de uma câmera), a partir de um histograma de log2(Y) do alvo HDR.
//!
//! Medição para o espaço (quase tudo preto): duas medidas, combinadas em stops:
//! * **quantil alto** ([`MeterTuning::quantile`], padrão 99%): o brilho do "fundo claro" da
//!   cena (a faixa da Via Láctea, o disco da galáxia vista de fora). Ignora o 1% mais claro,
//!   então uma estrela sozinha não manda na exposição;
//! * **média linear** ponderada: a iluminação total recebida (o que o olho integra). Puxa a
//!   exposição para baixo quando uma estrela muito próxima enche boa parte da tela.
//!
//! Cada medida pede uma correção (stops) para chegar ao seu alvo; a correção final é a média
//! ponderada das duas. O resultado é limitado a `m_white_min..=m_white_max`: o limite de baixo
//! (menos luz) garante que uma estrela muito próxima continue ofuscante, o de cima evita que um
//! céu vazio vire ruído. A compensação do usuário (`bias_mag`) soma-se depois dos limites.
//!
//! Exposição em magnitudes: `m_white` é a magnitude que deposita um pixel branco; MAIOR = mais
//! luz. Um stop (×2) = 2.5·log10(2) ≈ 0.753 mag.

/// Número de faixas do histograma do medidor.
pub const METER_BINS: usize = 64;
/// Magnitudes por stop (fator 2 de luz).
pub const MAG_PER_STOP: f64 = 0.752_574_989_159_953_3;

/// Limites e tempos padrão (ver [`AutoExposureConfig`]).
pub const AE_DEFAULT_MIN: f64 = -4.0;
pub const AE_DEFAULT_MAX: f64 = 7.0;
pub const AE_DEFAULT_TAU_BRIGHTEN: f64 = 2.5;
pub const AE_DEFAULT_TAU_DARKEN: f64 = 0.8;

/// Histograma ponderado (pesos inteiros) de log2(Y), Y linear com 1.0 = branco, depois da
/// exposição e antes do corte. A faixa `i` cobre `[log2_min + i·w, log2_min + (i+1)·w)`,
/// `w = (log2_max − log2_min)/METER_BINS`; abaixo da faixa (inclusive preto) conta na faixa 0,
/// acima na última.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumHistogram {
    pub bins: [u32; METER_BINS],
    pub log2_min: f32,
    pub log2_max: f32,
}

impl LumHistogram {
    pub fn new(log2_min: f32, log2_max: f32) -> Self {
        LumHistogram { bins: [0; METER_BINS], log2_min, log2_max }
    }

    pub fn bin_width(&self) -> f64 {
        (self.log2_max as f64 - self.log2_min as f64) / METER_BINS as f64
    }

    /// Faixa de um valor linear `y`.
    pub fn bin_of(&self, y: f32) -> usize {
        if !(y > 0.0) {
            return 0;
        }
        let t = (y.log2() - self.log2_min) / (self.log2_max - self.log2_min);
        ((t * METER_BINS as f32).floor().max(0.0) as usize).min(METER_BINS - 1)
    }

    /// Soma `weight` à faixa de `y`.
    pub fn add(&mut self, y: f32, weight: u32) {
        let b = self.bin_of(y);
        self.bins[b] = self.bins[b].saturating_add(weight);
    }

    pub fn total(&self) -> u64 {
        self.bins.iter().map(|&b| b as u64).sum()
    }
}

/// Parâmetros da medição (constantes de "gosto"; os padrões foram ajustados com capturas).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterTuning {
    /// Quantil do histograma usado como "fundo claro" (0.99 = ignora o 1% mais claro).
    pub quantile: f64,
    /// Nível linear desejado para esse quantil.
    pub quantile_target: f64,
    /// Nível linear desejado para a média linear.
    pub mean_target: f64,
    /// Peso do quantil na correção (o resto vai para a média).
    pub quantile_weight: f64,
}

impl Default for MeterTuning {
    fn default() -> Self {
        MeterTuning { quantile: 0.99, quantile_target: 0.30, mean_target: 0.03, quantile_weight: 0.5 }
    }
}

/// Resultado de uma medição.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metering {
    /// log2 do quantil alto.
    pub quantile_log2: f64,
    /// log2 da média linear (−∞ se tudo preto).
    pub mean_log2: f64,
    /// Correção pedida, em stops (positivo = mais luz).
    pub correction_stops: f64,
}

/// Mede o histograma. `None` se vazio.
pub fn meter(h: &LumHistogram, t: &MeterTuning) -> Option<Metering> {
    let total = h.total();
    if total == 0 {
        return None;
    }
    let w = h.bin_width();
    let lo = h.log2_min as f64;
    // Quantil com interpolação linear dentro da faixa.
    let want = t.quantile.clamp(0.0, 1.0) * total as f64;
    let mut acc = 0.0;
    let mut q = h.log2_max as f64;
    for (i, &b) in h.bins.iter().enumerate() {
        let b = b as f64;
        if b > 0.0 && acc + b >= want {
            let frac = ((want - acc) / b).clamp(0.0, 1.0);
            q = lo + (i as f64 + frac) * w;
            break;
        }
        acc += b;
    }
    // Média linear pelo centro de cada faixa; a faixa 0 (abaixo da faixa / preto) conta zero.
    let sum: f64 = h.bins.iter().enumerate().skip(1).map(|(i, &b)| b as f64 * (lo + (i as f64 + 0.5) * w).exp2()).sum();
    let mean = sum / total as f64;
    let mean_log2 = if mean > 0.0 { mean.log2() } else { f64::NEG_INFINITY };
    // Sem sinal (tudo preto): a média pede "o máximo"; limita a algo grande e finito.
    let floor = lo - 1.0;
    let c_q = t.quantile_target.log2() - q.max(floor);
    let c_m = t.mean_target.log2() - mean_log2.max(floor);
    let wq = t.quantile_weight.clamp(0.0, 1.0);
    Some(Metering { quantile_log2: q, mean_log2, correction_stops: wq * c_q + (1.0 - wq) * c_m })
}

/// Opções do usuário.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoExposureConfig {
    pub enabled: bool,
    /// Menor `m_white` (menos luz) que o automático escolhe. Estrelas que passam disso continuam
    /// ofuscantes, como devem.
    pub m_white_min: f64,
    /// Maior `m_white` (mais luz) que o automático escolhe.
    pub m_white_max: f64,
    /// Compensação (mag; positivo = mais claro), somada depois dos limites.
    pub bias_mag: f64,
    /// Constante de tempo (s) para clarear (a cena ficou mais escura): o olho é lento aqui.
    pub tau_brighten_s: f64,
    /// Constante de tempo (s) para escurecer (a cena ficou mais clara): rápido.
    pub tau_darken_s: f64,
}

impl Default for AutoExposureConfig {
    fn default() -> Self {
        AutoExposureConfig {
            enabled: false,
            m_white_min: AE_DEFAULT_MIN,
            m_white_max: AE_DEFAULT_MAX,
            bias_mag: 0.0,
            tau_brighten_s: AE_DEFAULT_TAU_BRIGHTEN,
            tau_darken_s: AE_DEFAULT_TAU_DARKEN,
        }
    }
}

/// Controlador: guarda a exposição automática atual (sem a compensação) e o alvo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoExposure {
    pub config: AutoExposureConfig,
    pub tuning: MeterTuning,
    /// Exposição automática atual, sem compensação (`m_white`).
    current: f64,
    /// Alvo (sem compensação), já dentro dos limites.
    target: f64,
    /// Última medição usada.
    pub last: Option<Metering>,
}

impl AutoExposure {
    pub fn new(config: AutoExposureConfig, start_m_white: f64) -> Self {
        let s = start_m_white - config.bias_mag;
        AutoExposure { config, tuning: MeterTuning::default(), current: s, target: s, last: None }
    }

    /// Recomeça a partir de uma exposição final (com compensação), sem salto (ao ligar o modo).
    pub fn reset_to(&mut self, m_white: f64) {
        self.current = m_white - self.config.bias_mag;
        self.target = self.current;
        self.last = None;
    }

    /// Exposição final (`m_white` com compensação).
    pub fn m_white(&self) -> f64 {
        self.current + self.config.bias_mag
    }

    /// Alvo final (com compensação).
    pub fn target_m_white(&self) -> f64 {
        self.target + self.config.bias_mag
    }

    fn limits(&self) -> (f64, f64) {
        let (a, b) = (self.config.m_white_min, self.config.m_white_max);
        (a.min(b), a.max(b))
    }

    /// Processa um histograma medido com a exposição final `m_white_used` e atualiza o alvo.
    pub fn feed(&mut self, h: &LumHistogram, m_white_used: f64) {
        let Some(m) = meter(h, &self.tuning) else { return };
        self.last = Some(m);
        let ideal = m_white_used + m.correction_stops * MAG_PER_STOP;
        let (lo, hi) = self.limits();
        if ideal.is_finite() {
            self.target = ideal.clamp(lo, hi);
        }
    }

    /// Avança `dt` segundos rumo ao alvo (exponencial, constante de tempo conforme o sentido) e
    /// devolve a exposição final.
    pub fn step(&mut self, dt: f64) -> f64 {
        let (lo, hi) = self.limits();
        self.target = self.target.clamp(lo, hi);
        let tau = if self.target > self.current { self.config.tau_brighten_s } else { self.config.tau_darken_s };
        let a = if tau > 1e-6 { 1.0 - (-dt.max(0.0) / tau).exp() } else { 1.0 };
        self.current += (self.target - self.current) * a;
        if !self.current.is_finite() {
            self.current = self.target;
        }
        self.m_white()
    }

    /// Salta direto para o alvo.
    pub fn snap(&mut self) -> f64 {
        let (lo, hi) = self.limits();
        self.target = self.target.clamp(lo, hi);
        self.current = self.target;
        self.m_white()
    }

    /// Diferença |alvo − atual| em mag.
    pub fn error(&self) -> f64 {
        (self.target - self.current).abs()
    }
}

/// Quantização com histerese: segue `x` em degraus de `step`, só trocando de degrau quando `x`
/// se afasta mais que `hysteresis` do degrau atual. Usada para que a exposição automática (que
/// varia continuamente) não mude a magnitude limite a cada quadro.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quantizer {
    pub step: f64,
    pub hysteresis: f64,
    value: Option<f64>,
}

impl Quantizer {
    /// `hysteresis` deve ficar entre `step/2` e `step`.
    pub fn new(step: f64, hysteresis: f64) -> Self {
        Quantizer { step, hysteresis, value: None }
    }

    pub fn update(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value.unwrap_or(x);
        }
        let snapped = (x / self.step).round() * self.step;
        let v = match self.value {
            Some(v) if (x - v).abs() <= self.hysteresis => v,
            _ => snapped,
        };
        self.value = Some(v);
        v
    }

    pub fn reset(&mut self) {
        self.value = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LO: f32 = -20.0;
    const HI: f32 = 12.0;

    /// Histograma sintético: `n` pixels de valor `y` (peso 1).
    fn hist(parts: &[(f32, u32)]) -> LumHistogram {
        let mut h = LumHistogram::new(LO, HI);
        for &(y, n) in parts {
            h.add(y, n);
        }
        h
    }

    /// Exposição que o controlador escolhe para uma cena (luz linear com exposição `m0`),
    /// iterando a realimentação como o app faz (a cena escala com a exposição).
    fn converge(ae: &mut AutoExposure, scene_at_m0: &[(f32, u32)], m0: f64) -> f64 {
        let mut m = ae.m_white();
        for _ in 0..400 {
            let gain = 10f64.powf(0.4 * (m - m0)) as f32;
            let parts: Vec<(f32, u32)> = scene_at_m0.iter().map(|&(y, n)| (y * gain, n)).collect();
            ae.feed(&hist(&parts), m);
            m = ae.step(0.1);
        }
        m
    }

    #[test]
    fn histogram_bins() {
        let h = LumHistogram::new(LO, HI);
        assert_eq!(h.bin_of(0.0), 0);
        assert_eq!(h.bin_of(-1.0), 0);
        assert_eq!(h.bin_of(1e-30), 0);
        assert_eq!(h.bin_of(1e30), METER_BINS - 1);
        assert_eq!(h.bin_width(), 0.5);
        // 1.0 → log2 = 0 → faixa (0 − (−20))/0.5 = 40
        assert_eq!(h.bin_of(1.0), 40);
        assert_eq!(h.bin_of(1.5), 41);
    }

    #[test]
    fn meter_is_exposure_invariant() {
        // Mesma cena medida com exposições diferentes pede o mesmo m_white final.
        let scene = [(0.0, 900_000), (0.01, 90_000), (0.2, 9_000), (5.0, 1_000)];
        let t = MeterTuning::default();
        let ideal = |gain_mag: f64| {
            let g = 10f64.powf(0.4 * gain_mag) as f32;
            let p: Vec<_> = scene.iter().map(|&(y, n)| (y * g, n)).collect();
            gain_mag + meter(&hist(&p), &t).unwrap().correction_stops * MAG_PER_STOP
        };
        let a = ideal(0.0);
        let b = ideal(2.0);
        let c = ideal(-1.5);
        assert!((a - b).abs() < 0.3 && (a - c).abs() < 0.3, "{a} {b} {c}");
    }

    #[test]
    fn dark_sky_goes_to_max_and_star_filling_screen_to_min() {
        let cfg = AutoExposureConfig { enabled: true, ..Default::default() };
        // céu quase preto com poucas estrelas fracas
        let mut ae = AutoExposure::new(cfg, 3.0);
        let m = converge(&mut ae, &[(0.0, 999_000), (1e-4, 1_000)], 3.0);
        assert!((m - cfg.m_white_max).abs() < 1e-3, "céu escuro: {m}");
        // estrela enchendo a tela: muito acima do branco em tudo
        let mut ae = AutoExposure::new(cfg, 3.0);
        let m = converge(&mut ae, &[(5e3, 1_000_000)], 3.0);
        assert!((m - cfg.m_white_min).abs() < 1e-3, "estrela: {m}");
        // e mesmo no limite a estrela segue muito acima do branco: 5e3 × 10^(0.4·(−4−3)) ≈ 8
        assert!(5e3 * 10f64.powf(0.4 * (m - 3.0)) > 4.0);
    }

    #[test]
    fn milky_way_core_lands_inside_limits() {
        let cfg = AutoExposureConfig { enabled: true, ..Default::default() };
        let mut ae = AutoExposure::new(cfg, 3.0);
        // fundo difuso largo: metade da tela com brilho 0.05–0.2, o resto escuro
        let scene = [(0.002, 400_000), (0.05, 300_000), (0.2, 200_000), (0.6, 95_000), (20.0, 5_000)];
        let m = converge(&mut ae, &scene, 3.0);
        assert!(m > cfg.m_white_min + 0.5 && m < cfg.m_white_max - 0.5, "{m}");
        // nesse ponto o quantil fica perto do alvo (mais claro que o fundo médio, abaixo do branco)
        let q = ae.last.unwrap().quantile_log2.exp2();
        assert!(q > 0.05 && q < 1.0, "quantil {q}");
    }

    #[test]
    fn single_bright_star_barely_moves_exposure() {
        let cfg = AutoExposureConfig { enabled: true, ..Default::default() };
        let base = [(0.001, 600_000), (0.03, 300_000), (0.2, 100_000)];
        let mut a = AutoExposure::new(cfg, 3.0);
        let m_without = converge(&mut a, &base, 3.0);
        let mut with = base.to_vec();
        // estrela saturada (energia total ~1000 pixels brancos, como Sirius ~7 mag acima do
        // branco) cobrindo 0.002% da tela
        with.push((50.0, 20));
        let mut b = AutoExposure::new(cfg, 3.0);
        let m_with = converge(&mut b, &with, 3.0);
        assert!((m_without - m_with).abs() < 0.5, "{m_without} vs {m_with}");
    }

    #[test]
    fn asymmetric_smoothing_and_bias() {
        let cfg = AutoExposureConfig { enabled: true, tau_brighten_s: 2.0, tau_darken_s: 0.5, ..Default::default() };
        let mut ae = AutoExposure::new(cfg, 0.0);
        // força alvos e mede quanto anda em 0.5 s
        ae.target = 4.0;
        let up = ae.step(0.5);
        ae.reset_to(4.0);
        ae.target = 0.0;
        let down = 4.0 - ae.step(0.5);
        assert!(up > 0.0 && down > up, "clarear {up} < escurecer {down}");
        assert!((up - 4.0 * (1.0 - (-0.25f64).exp())).abs() < 1e-9);
        // a compensação soma depois dos limites
        let mut ae = AutoExposure::new(AutoExposureConfig { bias_mag: 1.0, ..cfg }, 0.0);
        ae.target = 100.0;
        assert!((ae.snap() - (cfg.m_white_max + 1.0)).abs() < 1e-9);
        assert_eq!(ae.target_m_white(), cfg.m_white_max + 1.0);
        // dt = 0 não anda; tau = 0 salta
        ae.reset_to(2.0);
        ae.target = 5.0;
        assert_eq!(ae.step(0.0), 2.0);
        ae.config.tau_brighten_s = 0.0;
        assert_eq!(ae.step(0.016), 5.0 + 1.0);
    }

    #[test]
    fn empty_histogram_is_ignored() {
        let mut ae = AutoExposure::new(AutoExposureConfig::default(), 3.0);
        ae.feed(&LumHistogram::new(LO, HI), 3.0);
        assert_eq!(ae.last, None);
        assert_eq!(ae.step(1.0), 3.0);
    }

    #[test]
    fn quantizer_hysteresis() {
        let mut q = Quantizer::new(0.5, 0.35);
        assert_eq!(q.update(10.1), 10.0);
        assert_eq!(q.update(10.3), 10.0); // dentro da histerese
        assert_eq!(q.update(10.34), 10.0);
        assert_eq!(q.update(10.4), 10.5); // passou: vai para o degrau mais próximo
        assert_eq!(q.update(10.2), 10.5); // volta um pouco: fica
        assert_eq!(q.update(10.1), 10.0);
        assert_eq!(q.update(f64::NAN), 10.0);
        // oscilação pequena em torno de uma fronteira não troca de degrau
        let mut changes = 0;
        let mut last = q.update(10.25);
        for i in 0..1000 {
            let v = q.update(10.25 + 0.1 * ((i as f64) * 0.7).sin());
            if v != last {
                changes += 1;
                last = v;
            }
        }
        assert_eq!(changes, 0);
        q.reset();
        assert_eq!(q.update(3.76), 4.0);
    }
}
