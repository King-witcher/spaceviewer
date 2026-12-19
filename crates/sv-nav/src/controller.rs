use glam::{DQuat, DVec3, Vec2, Vec3};
use sv_core::frame::KM_PC;

use crate::camera::{normalize_or_identity, Camera};

/// Menor velocidade-base: 1 m/s (em pc/s).
pub const MIN_SPEED: f64 = 1.0e-3 * KM_PC;
/// Maior velocidade-base: 1 Mpc/s (em pc/s).
pub const MAX_SPEED: f64 = 1.0e6;
/// Fator multiplicativo por degrau ("notch") da roda do mouse.
pub const SPEED_NOTCH_FACTOR: f64 = 1.5;
/// Multiplicador do boost.
pub const BOOST_FACTOR: f64 = 10.0;
/// Velocidade-base inicial (pc/s).
pub const DEFAULT_SPEED: f64 = 1.0;
/// Maior passo de tempo integrado por `update` (s). Um quadro mais longo que isto (travada,
/// depurador, janela arrastada) é tratado como tendo durado `MAX_DT`, para a câmera não saltar.
pub const MAX_DT: f64 = 0.25;
/// Limite do mundo: cada coordenada da câmera fica em ±`WORLD_LIMIT_PC` (1 Gpc).
pub const WORLD_LIMIT_PC: f64 = 1.0e9;

/// Menor distância de parada aceita por `fly_to` (pc; ~3 km).
const MIN_STOP_DISTANCE: f64 = 1.0e-13;

/// Entrada abstrata de um quadro. O app converte teclado/mouse/gamepad nisto.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NavInput {
    /// Translação nos eixos locais, cada eixo em −1..1: `x` direita, `y` cima, `z` FRENTE.
    /// Vetores mais longos que 1 são encurtados para 1 (diagonal não é mais rápida).
    pub translate: Vec3,
    /// Eixo de roll em −1..1 (taxa): positivo gira a câmera no sentido horário visto de trás
    /// (o horizonte "cai" para a esquerda). Multiplicado por [`NavTuning::roll_rate`].
    pub roll: f32,
    /// Giro acumulado no quadro, em radianos (já multiplicado pela sensibilidade do mouse ou,
    /// no gamepad, por taxa × dt): `x` = yaw, positivo para a DIREITA; `y` = pitch, positivo
    /// para CIMA.
    pub look: Vec2,
    /// Degraus da roda do mouse no quadro: cada +1 multiplica a velocidade-base por 1.5.
    pub speed_notches: f32,
    /// Multiplica a velocidade por 10 enquanto ativo.
    pub boost: bool,
    /// Freio: ignora `translate` e para rapidamente.
    pub brake: bool,
}

impl NavInput {
    /// Há comando de rotação neste quadro?
    pub fn has_rotation(&self) -> bool {
        self.roll != 0.0 || self.look != Vec2::ZERO
    }

    /// Há comando manual de movimento (translação, rotação ou freio)? É o que cancela um voo
    /// automático; roda do mouse e boost sozinhos não cancelam.
    pub fn has_motion(&self) -> bool {
        self.translate != Vec3::ZERO || self.brake || self.has_rotation()
    }

    /// Cópia com valores não finitos zerados e eixos limitados a −1..1.
    fn sanitized(&self) -> NavInput {
        let f = |v: f32| if v.is_finite() { v } else { 0.0 };
        NavInput {
            translate: Vec3::new(f(self.translate.x), f(self.translate.y), f(self.translate.z)).clamp_length_max(1.0),
            roll: f(self.roll).clamp(-1.0, 1.0),
            look: Vec2::new(f(self.look.x), f(self.look.y)),
            speed_notches: f(self.speed_notches),
            boost: self.boost,
            brake: self.brake,
        }
    }
}

/// Constantes de "sensação" do controle. Os padrões imitam o voo livre do SpaceEngine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavTuning {
    /// Constante de tempo (s) com que a velocidade se aproxima da desejada (inércia).
    pub accel_time: f64,
    /// Constante de tempo (s) do freio.
    pub brake_time: f64,
    /// Constante de tempo (s) da suavização da rotação.
    pub turn_time: f64,
    /// Taxa de roll com o eixo no máximo (rad/s).
    pub roll_rate: f64,
    /// Velocidade automática: velocidade-base = distância ao objeto mais próximo × isto (1/s).
    pub auto_speed_per_distance: f64,
    /// Duração mínima e máxima de um voo `fly_to` (s); cresce com o log da razão de distâncias.
    pub flight_time_min: f64,
    pub flight_time_max: f64,
    /// Duração do giro inicial de um voo e de um `look_at` (s).
    pub turn_duration: f64,
}

impl Default for NavTuning {
    fn default() -> Self {
        NavTuning {
            accel_time: 0.2,
            brake_time: 0.05,
            turn_time: 0.06,
            roll_rate: 1.2,
            auto_speed_per_distance: 0.5,
            flight_time_min: 3.0,
            flight_time_max: 5.0,
            turn_duration: 1.0,
        }
    }
}

/// Resultado de um `update`: a câmera no fim do quadro e na abertura do obturador.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraMotion {
    /// Câmera no instante atual `t` (fechamento do obturador).
    pub now: Camera,
    /// Câmera em `t − dt/2` (abertura de um obturador de 180°): posição por interpolação linear
    /// em `f64` e orientação por slerp entre o quadro anterior e o atual.
    pub shutter_open: Camera,
}

#[derive(Clone, Copy, Debug)]
struct Flight {
    target: DVec3,
    /// Unitário, do alvo para a câmera: a câmera anda sobre esta reta.
    dir: DVec3,
    ln_start: f64,
    ln_end: f64,
    stop: f64,
    from_orient: DQuat,
    to_orient: DQuat,
    t: f64,
    duration: f64,
    turn_duration: f64,
    /// Atraso (s) antes de começar a andar, para o giro sair na frente.
    lead: f64,
}

#[derive(Clone, Copy, Debug)]
struct Turn {
    target: DVec3,
    from_orient: DQuat,
    t: f64,
    duration: f64,
}

#[derive(Clone, Copy, Debug)]
enum Autopilot {
    Flight(Flight),
    Turn(Turn),
}

/// Curva de suavização C² (velocidade e aceleração nulas nas pontas): 6s⁵ − 15s⁴ + 10s³.
fn ease(s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    s * s * s * (s * (6.0 * s - 15.0) + 10.0)
}

/// Decaimento exponencial exato num passo `dt` com constante de tempo `tau`:
/// devolve `(e^(−dt/τ), ∫₀^dt e^(−t/τ) dt = τ(1 − e^(−dt/τ)))`.
fn decay(dt: f64, tau: f64) -> (f64, f64) {
    if tau.is_nan() || tau <= 0.0 {
        return (0.0, 0.0);
    }
    let x = -dt / tau;
    (x.exp(), -tau * x.exp_m1())
}

/// Controle de navegação em "voo livre", como no SpaceEngine.
///
/// * Translação nos eixos locais com inércia: a velocidade se aproxima exponencialmente da
///   desejada (constante [`NavTuning::accel_time`]). A integração é a solução EXATA em `dt`
///   dessa equação, então a trajetória não depende do framerate.
/// * Rotação em torno dos eixos locais (sem gimbal lock), suavizada do mesmo jeito.
/// * Velocidade-base em degraus multiplicativos (×1.5 por notch) de 1 m/s a 1 Mpc/s; boost ×10.
///   Opcionalmente automática: proporcional à distância ao objeto mais próximo.
/// * Piloto automático: [`Controller::fly_to`] e [`Controller::look_at`].
///
/// Precisão: com posições `f64` em pc no referencial galactocêntrico, perto do Sol
/// (|pos| ≈ 8 kpc) a resolução da posição é ≈ 1.8e-12 pc ≈ 56 km. Deslocamentos por quadro
/// menores que isso não se perdem — são acumulados (soma compensada) e a câmera avança em
/// passos de ~56 km —, mas movimento contínuo mais fino que essa grade não é representável.
#[derive(Clone, Debug)]
pub struct Controller {
    camera: Camera,
    /// Velocidade linear (mundo, pc/s).
    vel: DVec3,
    /// Deslocamento ainda não representável em `camera.pos` (soma compensada).
    residual: DVec3,
    /// Velocidade angular suavizada das entradas em taxa (eixos locais, rad/s).
    ang_vel: DVec3,
    /// Giro ainda não aplicado das entradas em ângulo (eixos locais, rad).
    ang_pending: DVec3,
    /// Velocidade-base manual (pc/s).
    speed: f64,
    auto_speed: bool,
    /// Fator do usuário sobre a velocidade automática (ajustado pela roda do mouse).
    auto_factor: f64,
    nearest_distance: f64,
    autopilot: Option<Autopilot>,
    /// Constantes de sensação; podem ser alteradas a qualquer momento.
    pub tuning: NavTuning,
}

impl Default for Controller {
    /// Começa na posição "home" ([`Camera::home`]).
    fn default() -> Self {
        Controller::new(Camera::home())
    }
}

impl Controller {
    pub fn new(camera: Camera) -> Controller {
        Controller {
            camera: Camera::new(camera.pos, camera.orient),
            vel: DVec3::ZERO,
            residual: DVec3::ZERO,
            ang_vel: DVec3::ZERO,
            ang_pending: DVec3::ZERO,
            speed: DEFAULT_SPEED,
            auto_speed: false,
            auto_factor: 1.0,
            nearest_distance: f64::INFINITY,
            autopilot: None,
            tuning: NavTuning::default(),
        }
    }

    /// Câmera atual.
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Teletransporta: define a câmera, zera velocidades e cancela o piloto automático.
    /// O próximo `update` não gera rastro de motion blur pelo salto. Valores não finitos são
    /// ignorados (mantém-se o componente atual).
    pub fn set_camera(&mut self, camera: Camera) {
        if camera.pos.is_finite() {
            self.camera.pos = camera.pos.clamp(DVec3::splat(-WORLD_LIMIT_PC), DVec3::splat(WORLD_LIMIT_PC));
        }
        if camera.orient.is_finite() {
            self.camera.orient = normalize_or_identity(camera.orient);
        }
        self.stop();
    }

    /// Volta para "home": a 1 AU do Sol olhando para ele, com o centro galáctico atrás e o polo
    /// norte galáctico para cima (ver [`Camera::home`]). É um teletransporte; para ir voando use
    /// `fly_to(SUN_POS, AU_PC)`.
    pub fn go_home(&mut self) {
        self.set_camera(Camera::home());
    }

    /// Zera as velocidades linear e angular e cancela o piloto automático.
    pub fn stop(&mut self) {
        self.vel = DVec3::ZERO;
        self.residual = DVec3::ZERO;
        self.ang_vel = DVec3::ZERO;
        self.ang_pending = DVec3::ZERO;
        self.autopilot = None;
    }

    /// Velocidade linear atual (mundo, pc/s). Durante um voo automático é a velocidade medida.
    pub fn velocity(&self) -> DVec3 {
        self.vel
    }

    /// Módulo da velocidade atual (pc/s) — o que o HUD mostra.
    pub fn current_speed(&self) -> f64 {
        self.vel.length()
    }

    /// Velocidade-base efetiva (pc/s), sem boost: a manual ou, no modo automático com distância
    /// conhecida, `distância × tuning.auto_speed_per_distance × fator do usuário`. Sempre em
    /// [`MIN_SPEED`]..=[`MAX_SPEED`].
    pub fn speed(&self) -> f64 {
        if self.auto_speed && self.nearest_distance.is_finite() {
            (self.nearest_distance * self.tuning.auto_speed_per_distance * self.auto_factor).clamp(MIN_SPEED, MAX_SPEED)
        } else {
            self.speed
        }
    }

    /// Define a velocidade-base manual (pc/s), limitada a [`MIN_SPEED`]..=[`MAX_SPEED`].
    pub fn set_speed(&mut self, pc_per_s: f64) {
        if pc_per_s.is_finite() {
            self.speed = pc_per_s.clamp(MIN_SPEED, MAX_SPEED);
        }
    }

    /// Muda a velocidade-base em `notches` degraus de ×1.5 (negativo reduz). No modo automático
    /// ajusta o fator do usuário sobre a velocidade automática (limitado a 1e-3..1e3).
    pub fn adjust_speed(&mut self, notches: f64) {
        if !notches.is_finite() || notches == 0.0 {
            return;
        }
        // limitar o expoente evita overflow; ±200 degraus já cobrem toda a faixa
        let factor = SPEED_NOTCH_FACTOR.powf(notches.clamp(-200.0, 200.0));
        if self.auto_speed && self.nearest_distance.is_finite() {
            self.auto_factor = (self.auto_factor * factor).clamp(1.0e-3, 1.0e3);
        } else {
            self.speed = (self.speed * factor).clamp(MIN_SPEED, MAX_SPEED);
        }
    }

    /// Modo de velocidade automática ligado?
    pub fn auto_speed(&self) -> bool {
        self.auto_speed
    }

    /// Liga/desliga a velocidade automática. Ao desligar, a velocidade manual assume o valor
    /// efetivo do momento (sem salto).
    pub fn set_auto_speed(&mut self, on: bool) {
        if self.auto_speed && !on {
            self.speed = self.speed();
        }
        self.auto_speed = on;
    }

    pub fn toggle_auto_speed(&mut self) {
        self.set_auto_speed(!self.auto_speed);
    }

    /// Informa a distância (pc) da câmera ao objeto mais próximo (de preferência à superfície),
    /// usada pelo modo de velocidade automática. Infinito ou NaN = desconhecida (vale a
    /// velocidade manual).
    pub fn set_nearest_distance(&mut self, pc: f64) {
        self.nearest_distance = if pc.is_finite() { pc.max(0.0) } else { f64::INFINITY };
    }

    /// Há um voo `fly_to` em andamento?
    pub fn is_flying(&self) -> bool {
        matches!(self.autopilot, Some(Autopilot::Flight(_)))
    }

    /// Há piloto automático ativo (voo ou giro `look_at`)?
    pub fn autopilot_active(&self) -> bool {
        self.autopilot.is_some()
    }

    /// Cancela voo/giro automático, parando onde está.
    pub fn cancel_autopilot(&mut self) {
        if self.autopilot.take().is_some() {
            self.vel = DVec3::ZERO;
        }
    }

    /// Gira suavemente (≈ [`NavTuning::turn_duration`]) até encarar `target`, pelo menor giro.
    /// A translação manual continua valendo; qualquer comando de rotação cancela.
    pub fn look_at(&mut self, target: DVec3) {
        if !target.is_finite() {
            return;
        }
        if matches!(self.autopilot, Some(Autopilot::Flight(_))) {
            self.vel = DVec3::ZERO;
        }
        self.ang_vel = DVec3::ZERO;
        self.ang_pending = DVec3::ZERO;
        self.autopilot = Some(Autopilot::Turn(Turn {
            target,
            from_orient: self.camera.orient,
            t: 0.0,
            duration: self.tuning.turn_duration.max(0.0),
        }));
    }

    /// Voa até `target`, parando a `stop_distance` (pc) do ponto: gira para encarar o alvo
    /// (slerp) e aproxima-se em linha reta com a DISTÂNCIA interpolada em escala logarítmica
    /// (a velocidade é proporcional à distância que falta: rápido longe, suave na chegada).
    /// Dura de 3 a 5 s conforme a razão entre as distâncias inicial e final. Se a câmera já está
    /// mais perto que `stop_distance`, recua até ela. Qualquer comando manual de movimento
    /// cancela (ver [`NavInput::has_motion`]). Alvo não finito é ignorado.
    pub fn fly_to(&mut self, target: DVec3, stop_distance: f64) {
        if !target.is_finite() {
            return;
        }
        let stop = if stop_distance.is_finite() { stop_distance.max(MIN_STOP_DISTANCE) } else { MIN_STOP_DISTANCE };
        let offset = self.camera.pos - target;
        let d0 = offset.length();
        // em cima do alvo: recua ao longo da visada, de modo a terminar olhando para ele
        let dir = if d0 > MIN_STOP_DISTANCE { offset / d0 } else { -self.camera.forward() };
        let d0 = d0.max(MIN_STOP_DISTANCE);
        let (ln_start, ln_end) = (d0.ln(), stop.ln());
        let t = &self.tuning;
        let duration = (t.flight_time_min + 0.1 * (ln_start - ln_end).abs()).clamp(t.flight_time_min, t.flight_time_max.max(t.flight_time_min));
        let turn_duration = t.turn_duration.clamp(0.0, duration);
        let to_orient = self.camera.orientation_facing(self.camera.pos - dir);
        self.stop();
        self.autopilot = Some(Autopilot::Flight(Flight {
            target,
            dir,
            ln_start,
            ln_end,
            stop,
            from_orient: self.camera.orient,
            to_orient,
            t: 0.0,
            duration,
            turn_duration,
            lead: 0.5 * turn_duration,
        }));
    }

    /// Avança a simulação em `dt` segundos com a entrada do quadro.
    ///
    /// `dt` negativo ou não finito vale 0; maior que [`MAX_DT`] vale `MAX_DT`. Entradas não
    /// finitas são tratadas como zero. Nunca produz NaN.
    pub fn update(&mut self, dt: f64, input: &NavInput) -> CameraMotion {
        let dt = if dt.is_finite() { dt.clamp(0.0, MAX_DT) } else { 0.0 };
        let input = input.sanitized();
        let prev = self.camera;

        self.adjust_speed(input.speed_notches as f64);
        match self.autopilot {
            Some(Autopilot::Flight(_)) if input.has_motion() => self.cancel_autopilot(),
            Some(Autopilot::Turn(_)) if input.has_rotation() => self.autopilot = None,
            _ => {}
        }

        match self.autopilot {
            Some(Autopilot::Flight(flight)) => self.step_flight(flight, dt),
            Some(Autopilot::Turn(mut turn)) => {
                turn.t += dt;
                // orientação provisória (define a direção do empuxo), translação, e então a
                // orientação final já com a nova posição: ao terminar, encara o alvo exatamente
                self.camera.orient = self.turn_orientation(&turn);
                self.step_translation(dt, &input, prev.orient);
                self.camera.orient = self.turn_orientation(&turn);
                self.autopilot = if turn.t >= turn.duration { None } else { Some(Autopilot::Turn(turn)) };
            }
            None => {
                self.step_rotation(dt, &input);
                self.step_translation(dt, &input, prev.orient);
            }
        }

        CameraMotion { now: self.camera, shutter_open: prev.interpolate(&self.camera, 0.5) }
    }

    /// Rotação manual em torno dos eixos locais, com suavização exponencial exata em `dt`.
    fn step_rotation(&mut self, dt: f64, input: &NavInput) {
        let (a, integral) = decay(dt, self.tuning.turn_time);
        // Entrada em taxa (roll): a velocidade angular persegue a taxa pedida.
        // Horário visto de trás = rotação negativa em torno de +Z local.
        let rate = DVec3::new(0.0, 0.0, -(input.roll as f64) * self.tuning.roll_rate);
        let mut delta = rate * dt + (self.ang_vel - rate) * integral;
        self.ang_vel = rate + (self.ang_vel - rate) * a;
        // Entrada em ângulo (look): entra num reservatório que escoa exponencialmente.
        // Cima = rotação positiva em torno de +X local; direita = negativa em torno de +Y local.
        self.ang_pending += DVec3::new(input.look.y as f64, -(input.look.x as f64), 0.0);
        delta += self.ang_pending * (1.0 - a);
        self.ang_pending *= a;
        // corta as caudas das exponenciais (evita movimento residual eterno)
        if rate == DVec3::ZERO && self.ang_vel.length_squared() < 1e-18 {
            self.ang_vel = DVec3::ZERO;
        }
        if self.ang_pending.length_squared() < 1e-18 {
            delta += self.ang_pending;
            self.ang_pending = DVec3::ZERO;
        }
        if delta != DVec3::ZERO {
            self.camera.orient = normalize_or_identity(self.camera.orient * DQuat::from_scaled_axis(delta));
        }
    }

    /// Translação com inércia: solução exata de `dv/dt = (v_alvo − v)/τ` no passo `dt`.
    /// `orient_start` é a orientação no início do quadro; a direção desejada usa a orientação do
    /// MEIO do quadro (regra do ponto médio), para girar e andar ao mesmo tempo não depender do
    /// framerate.
    fn step_translation(&mut self, dt: f64, input: &NavInput, orient_start: DQuat) {
        let base = self.speed();
        let axes = DVec3::new(input.translate.x as f64, input.translate.y as f64, -(input.translate.z as f64));
        let thrusting = !input.brake && axes != DVec3::ZERO;
        let (target, tau) = if input.brake {
            (DVec3::ZERO, self.tuning.brake_time)
        } else if thrusting {
            let orient_mid = normalize_or_identity(orient_start.slerp(self.camera.orient, 0.5));
            let boost = if input.boost { BOOST_FACTOR } else { 1.0 };
            (orient_mid * axes * (base * boost), self.tuning.accel_time)
        } else {
            (DVec3::ZERO, self.tuning.accel_time)
        };
        let (a, integral) = decay(dt, tau);
        let step = target * dt + (self.vel - target) * integral;
        self.vel = target + (self.vel - target) * a;
        if !thrusting && self.vel.length_squared() < (1.0e-6 * base).powi(2) {
            self.vel = DVec3::ZERO;
        }
        self.advance(step);
    }

    /// Soma `step` à posição sem perder deslocamentos menores que a resolução de `f64`.
    fn advance(&mut self, step: DVec3) {
        let want = self.residual + step;
        let limit = DVec3::splat(WORLD_LIMIT_PC);
        let new_pos = (self.camera.pos + want).clamp(-limit, limit);
        self.residual = want - (new_pos - self.camera.pos);
        if !self.residual.is_finite() || self.residual.abs().max_element() > 1.0e-3 {
            // bateu no limite do mundo: descarta o que não coube
            self.residual = DVec3::ZERO;
        }
        self.camera.pos = new_pos;
    }

    fn step_flight(&mut self, mut f: Flight, dt: f64) {
        f.t += dt;
        let travel = f.duration - f.lead;
        let s = if travel > 0.0 { ((f.t - f.lead) / travel).clamp(0.0, 1.0) } else { 1.0 };
        let done = f.t >= f.duration;
        let distance = if done { f.stop } else { (f.ln_start + (f.ln_end - f.ln_start) * ease(s)).exp() };
        let limit = DVec3::splat(WORLD_LIMIT_PC);
        let new_pos = (f.target + f.dir * distance).clamp(-limit, limit);
        let turn = if f.turn_duration > 0.0 { (f.t / f.turn_duration).min(1.0) } else { 1.0 };
        self.camera.orient = normalize_or_identity(f.from_orient.slerp(f.to_orient, ease(turn)));
        if dt > 0.0 {
            self.vel = (new_pos - self.camera.pos) / dt;
        }
        self.camera.pos = new_pos;
        if done {
            self.camera.orient = f.to_orient;
            self.vel = DVec3::ZERO;
            self.autopilot = None;
        } else {
            self.autopilot = Some(Autopilot::Flight(f));
        }
    }

    /// Orientação de um giro `look_at` no instante `turn.t`, para a posição atual da câmera (o
    /// alvo é reavaliado a cada quadro: a câmera pode estar transladando).
    fn turn_orientation(&self, turn: &Turn) -> DQuat {
        let s = if turn.t < turn.duration { turn.t / turn.duration } else { 1.0 };
        let from = Camera { pos: self.camera.pos, orient: turn.from_orient };
        let to = from.orientation_facing(turn.target);
        if s >= 1.0 {
            to
        } else {
            normalize_or_identity(turn.from_orient.slerp(to, ease(s)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::quat_angle;
    use sv_core::frame::{AU_PC, SUN_POS};

    fn input() -> NavInput {
        NavInput::default()
    }

    fn assert_camera_valid(c: &Camera) {
        assert!(c.pos.is_finite(), "pos = {:?}", c.pos);
        assert!(c.orient.is_finite(), "orient = {:?}", c.orient);
        assert!((c.orient.length() - 1.0).abs() < 1e-12, "|q| = {}", c.orient.length());
    }

    /// Gerador determinístico simples (LCG) em −1..1.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn axes_and_signs() {
        // home: frente = +X, cima = +Z, direita = −Y
        let run = |inp: NavInput| {
            let mut c = Controller::default();
            for _ in 0..120 {
                c.update(1.0 / 60.0, &inp);
            }
            c
        };
        let home = Camera::home();
        let fwd = run(NavInput { translate: Vec3::new(0.0, 0.0, 1.0), ..input() });
        assert!((fwd.camera().pos - home.pos).normalize().dot(home.forward()) > 0.999_999);
        let right = run(NavInput { translate: Vec3::new(1.0, 0.0, 0.0), ..input() });
        assert!((right.camera().pos - home.pos).normalize().dot(home.right()) > 0.999_999);
        let up = run(NavInput { translate: Vec3::new(0.0, 1.0, 0.0), ..input() });
        assert!((up.camera().pos - home.pos).normalize().dot(home.up()) > 0.999_999);

        // look.x > 0: vira para a direita; look.y > 0: para cima
        let yaw = run(NavInput { look: Vec2::new(0.002, 0.0), ..input() });
        assert!(yaw.camera().forward().dot(home.right()) > 0.1);
        assert!(yaw.camera().forward().dot(home.up()).abs() < 1e-9);
        let pitch = run(NavInput { look: Vec2::new(0.0, 0.002), ..input() });
        assert!(pitch.camera().forward().dot(home.up()) > 0.1);
        assert!(pitch.camera().forward().dot(home.right()).abs() < 1e-9);
        // roll > 0: horário visto de trás -> o "cima" da câmera inclina para a direita
        let roll = run(NavInput { roll: 1.0, ..input() });
        assert!(roll.camera().up().dot(home.right()) > 0.1);
        assert!((roll.camera().forward() - home.forward()).length() < 1e-9);
    }

    #[test]
    fn total_look_angle_is_preserved() {
        // um giro de 0.5 rad entregue num único quadro acaba aplicado por inteiro, suavizado
        let mut c = Controller::default();
        let home = Camera::home();
        c.update(1.0 / 60.0, &NavInput { look: Vec2::new(0.5, 0.0), ..input() });
        let first = c.camera().forward().angle_between(home.forward());
        assert!(first > 0.05 && first < 0.3, "suavizado: {first}");
        for _ in 0..200 {
            c.update(1.0 / 60.0, &input());
        }
        assert!((c.camera().forward().angle_between(home.forward()) - 0.5).abs() < 1e-8);
        assert!((c.camera().up() - home.up()).length() < 1e-9);
    }

    #[test]
    fn orthonormal_after_many_rotations() {
        let mut c = Controller::default();
        let mut rng = Rng(42);
        for i in 0..200_000 {
            let inp = NavInput {
                look: Vec2::new(rng.next() * 0.2, rng.next() * 0.2),
                roll: rng.next(),
                translate: Vec3::new(rng.next(), rng.next(), rng.next()),
                ..input()
            };
            let dt = 0.001 + 0.03 * (rng.next() as f64 + 1.0) * 0.5;
            let m = c.update(dt, &inp);
            if i % 1000 == 0 {
                assert_camera_valid(&m.now);
                assert_camera_valid(&m.shutter_open);
            }
        }
        let cam = c.camera();
        assert_camera_valid(cam);
        let (f, r, u) = (cam.forward(), cam.right(), cam.up());
        for v in [f, r, u] {
            assert!((v.length() - 1.0).abs() < 1e-12);
        }
        assert!(f.dot(r).abs() < 1e-12 && f.dot(u).abs() < 1e-12 && r.dot(u).abs() < 1e-12);
        assert!((r.cross(u) + f).length() < 1e-12, "mão direita");
        let m = cam.view_rotation();
        let mtm = m * m.transpose();
        for (col, axis) in [(mtm.x_axis, Vec3::X), (mtm.y_axis, Vec3::Y), (mtm.z_axis, Vec3::Z)] {
            assert!((col - axis).length() < 1e-6, "{mtm:?}");
        }
        assert!((m.determinant() - 1.0).abs() < 1e-6);
    }

    /// Roteiro de entradas em função do tempo (só taxas e botões: independe do framerate).
    fn script(t: f64) -> NavInput {
        // as trocas caem em múltiplos de 0.5 s: quadro inteiro em todos os framerates testados
        if t < 1.5 {
            NavInput { translate: Vec3::new(0.3, -0.2, 1.0), roll: 0.7, boost: t >= 0.5, ..input() }
        } else if t < 2.5 {
            NavInput { roll: -1.0, ..input() } // soltou: inércia
        } else if t < 3.0 {
            NavInput { translate: Vec3::new(-1.0, 0.5, 0.0), ..input() }
        } else {
            NavInput { brake: true, ..input() }
        }
    }

    /// Roda o roteiro por 4 s e devolve a câmera a cada 0.5 s.
    fn fly_script(fps: u32) -> Vec<Camera> {
        let mut c = Controller::default();
        c.set_speed(3.0);
        let dt = 1.0 / fps as f64;
        let mut samples = Vec::new();
        for i in 0..(4 * fps) {
            c.update(dt, &script(i as f64 / fps as f64));
            if (i + 1) % (fps / 2) == 0 {
                samples.push(*c.camera());
            }
        }
        samples
    }

    #[test]
    fn framerate_independent_trajectory() {
        // acelera com roll e boost, solta (inércia), anda de lado, freia — a 30 e 240 fps (e
        // outros) a trajetória inteira é a mesma
        let reference = fly_script(240);
        let path = (reference.last().unwrap().pos - Camera::home().pos).length();
        assert!(path > 5.0, "andou {path} pc");
        let mut worst = (0.0f64, 0.0f64);
        for fps in [24, 30, 60, 144, 960] {
            let samples = fly_script(fps);
            assert_eq!(samples.len(), reference.len());
            for (k, (a, b)) in samples.iter().zip(&reference).enumerate() {
                let dp = (a.pos - b.pos).length() / path;
                let dq = quat_angle(a.orient, b.orient);
                assert!(dp < 1e-4, "{fps} fps, amostra {k}: Δpos = {dp:e} do percurso");
                assert!(dq < 1e-9, "{fps} fps, amostra {k}: Δângulo = {dq:e} rad");
                worst = (worst.0.max(dp), worst.1.max(dq));
            }
        }
        println!("pior desvio entre framerates: {:.1e} do percurso, {:.1e} rad", worst.0, worst.1);
    }

    #[test]
    fn framerate_independent_with_mouse_look() {
        // look é entregue como ângulo por quadro (taxa × dt): há no máximo meio quadro de atraso
        let run = |fps: u32| {
            let mut c = Controller::default();
            let dt = 1.0 / fps as f64;
            for _ in 0..(2 * fps) {
                let look = Vec2::new((0.8 * dt) as f32, (-0.3 * dt) as f32);
                c.update(dt, &NavInput { translate: Vec3::new(0.0, 0.0, 1.0), look, ..input() });
            }
            *c.camera()
        };
        let (a, b) = (run(30), run(240));
        let path = (a.pos - Camera::home().pos).length();
        assert!(quat_angle(a.orient, b.orient) < 0.02, "{}", quat_angle(a.orient, b.orient));
        assert!((a.pos - b.pos).length() < 0.02 * path);
    }

    #[test]
    fn inertia_matches_analytic_solution() {
        // partindo do repouso com alvo constante v: x(t) = v·(t − τ(1 − e^(−t/τ)))
        let tau = NavTuning::default().accel_time;
        for fps in [10.0, 60.0, 1000.0] {
            let mut c = Controller::default();
            c.set_speed(2.0);
            let start = c.camera().pos;
            let n = (1.5f64 * fps).round() as usize;
            for _ in 0..n {
                c.update(1.0 / fps, &NavInput { translate: Vec3::new(0.0, 0.0, 1.0), ..input() });
            }
            let t = n as f64 / fps;
            let expect = 2.0 * (t - tau * (1.0 - (-t / tau).exp()));
            let got = (c.camera().pos - start).length();
            assert!((got / expect - 1.0).abs() < 1e-9, "{fps} fps: {got} vs {expect}");
            let v_expect = 2.0 * (1.0 - (-t / tau).exp());
            assert!((c.current_speed() / v_expect - 1.0).abs() < 1e-9);
            // solta: a velocidade cai para 1/e em τ e a câmera para (de verdade) logo depois
            let v0 = c.current_speed();
            let k = (tau * fps).round() as usize;
            for _ in 0..k {
                c.update(1.0 / fps, &input());
            }
            let e = (-(k as f64 / fps) / tau).exp();
            assert!((c.current_speed() / (v0 * e) - 1.0).abs() < 1e-9);
            for _ in 0..(5.0 * fps) as usize {
                c.update(1.0 / fps, &input());
            }
            assert_eq!(c.velocity(), DVec3::ZERO);
            let rest = c.camera().pos;
            c.update(1.0 / fps, &input());
            assert_eq!(c.camera().pos, rest);
        }
    }

    #[test]
    fn brake_stops_quickly_and_diagonal_is_not_faster() {
        let mut c = Controller::default();
        for _ in 0..120 {
            c.update(1.0 / 60.0, &NavInput { translate: Vec3::new(1.0, 1.0, 1.0), ..input() });
        }
        assert!((c.current_speed() / DEFAULT_SPEED - 1.0).abs() < 1e-3, "{}", c.current_speed());
        // freio vence o acelerador
        for i in 0..60 {
            c.update(1.0 / 60.0, &NavInput { translate: Vec3::new(0.0, 0.0, 1.0), brake: true, ..input() });
            if i == 8 {
                // 0.15 s = 3 constantes de tempo do freio: já abaixo de 6% da velocidade
                assert!(c.current_speed() < 0.06 * DEFAULT_SPEED, "{}", c.current_speed());
            }
        }
        assert_eq!(c.velocity(), DVec3::ZERO);
    }

    #[test]
    fn speed_limits_and_notches() {
        let mut c = Controller::default();
        assert_eq!(c.speed(), DEFAULT_SPEED);
        c.update(0.016, &NavInput { speed_notches: 1.0, ..input() });
        assert!((c.speed() - 1.5).abs() < 1e-12);
        c.update(0.016, &NavInput { speed_notches: -2.0, ..input() });
        assert!((c.speed() - 1.0 / 1.5).abs() < 1e-12);
        c.update(0.016, &NavInput { speed_notches: 1.0e9, ..input() });
        assert_eq!(c.speed(), MAX_SPEED);
        c.update(0.016, &NavInput { speed_notches: f32::INFINITY, ..input() });
        assert_eq!(c.speed(), MAX_SPEED);
        // com boost no máximo: 10 Mpc/s, nunca mais
        for _ in 0..600 {
            c.update(1.0 / 60.0, &NavInput { translate: Vec3::new(0.0, 0.0, 5.0), boost: true, ..input() });
            assert!(c.current_speed() <= MAX_SPEED * BOOST_FACTOR * (1.0 + 1e-12));
        }
        assert!((c.current_speed() / (MAX_SPEED * BOOST_FACTOR) - 1.0).abs() < 1e-6);
        assert!(c.camera().pos.abs().max_element() <= WORLD_LIMIT_PC);
        c.update(0.016, &NavInput { speed_notches: -1.0e9, ..input() });
        assert_eq!(c.speed(), MIN_SPEED);
        // 1 m/s e 1 Mpc/s
        assert!((MIN_SPEED / KM_PC - 1.0e-3).abs() < 1e-15);
        assert_eq!(MAX_SPEED, 1.0e6);
        // de MIN a MAX em degraus de ×1.5: ~130 notches
        let notches = (MAX_SPEED / MIN_SPEED).ln() / SPEED_NOTCH_FACTOR.ln();
        assert!(notches > 120.0 && notches < 140.0, "{notches}");
        c.set_speed(f64::NAN);
        assert_eq!(c.speed(), MIN_SPEED);
        c.set_speed(1.0e99);
        assert_eq!(c.speed(), MAX_SPEED);
        c.set_speed(-5.0);
        assert_eq!(c.speed(), MIN_SPEED);
    }

    #[test]
    fn world_limit_holds() {
        let mut c = Controller::default();
        c.set_speed(MAX_SPEED);
        for _ in 0..3000 {
            c.update(0.25, &NavInput { translate: Vec3::new(0.0, 0.0, 1.0), boost: true, ..input() });
        }
        assert_camera_valid(c.camera());
        assert_eq!(c.camera().pos.x, WORLD_LIMIT_PC);
        c.set_camera(Camera::new(DVec3::splat(1e300), DQuat::IDENTITY));
        assert_eq!(c.camera().pos, DVec3::splat(WORLD_LIMIT_PC));
    }

    #[test]
    fn auto_speed_follows_nearest_distance() {
        let mut c = Controller::default();
        c.set_speed(7.0);
        c.set_auto_speed(true);
        // distância desconhecida: vale a manual
        assert_eq!(c.speed(), 7.0);
        c.set_nearest_distance(10.0);
        let k = c.tuning.auto_speed_per_distance;
        assert!((c.speed() - 10.0 * k).abs() < 1e-12);
        c.set_nearest_distance(1.0e-6);
        assert!((c.speed() - 1.0e-6 * k).abs() < 1e-18);
        // a roda ajusta o fator do usuário
        c.update(0.016, &NavInput { speed_notches: 2.0, ..input() });
        assert!((c.speed() / (1.0e-6 * k * 2.25) - 1.0).abs() < 1e-12);
        // limites
        c.set_nearest_distance(0.0);
        assert_eq!(c.speed(), MIN_SPEED);
        c.set_nearest_distance(1.0e30);
        assert_eq!(c.speed(), MAX_SPEED);
        c.set_nearest_distance(f64::NAN);
        assert_eq!(c.speed(), 7.0);
        // desligar mantém a velocidade efetiva
        c.set_nearest_distance(4.0);
        let eff = c.speed();
        c.toggle_auto_speed();
        assert!(!c.auto_speed());
        assert_eq!(c.speed(), eff);
        c.set_nearest_distance(400.0);
        assert_eq!(c.speed(), eff);
    }

    /// Roda um voo até o fim conferindo que a distância ao alvo é monotônica (só se aproxima,
    /// ou só se afasta quando começa mais perto que `stop`), sem ultrapassar. Devolve a duração.
    fn run_flight(c: &mut Controller, dt: f64, target: DVec3, stop: f64) -> f64 {
        let mut elapsed = 0.0;
        let mut frames = 0;
        let mut last = (c.camera().pos - target).length();
        let inward = stop <= last;
        while c.is_flying() {
            let m = c.update(dt, &input());
            assert_camera_valid(&m.now);
            assert_camera_valid(&m.shutter_open);
            let d = (m.now.pos - target).length();
            if inward {
                assert!(d <= last * (1.0 + 1e-6) && d >= stop * (1.0 - 1e-6), "{last} -> {d} (parada {stop})");
            } else {
                assert!(d >= last * (1.0 - 1e-6) && d <= stop * (1.0 + 1e-6), "{last} -> {d} (parada {stop})");
            }
            last = d;
            elapsed += dt;
            frames += 1;
            assert!(frames < 100_000, "voo não termina");
        }
        elapsed
    }

    #[test]
    fn flight_converges_and_stops() {
        // (alvo, distância de parada)
        let cases = [
            (SUN_POS + DVec3::new(-0.49, 2.48, -0.76), 1.0e-5), // estrela vizinha
            (DVec3::new(0.0, 0.0, 0.0), 100.0),                 // centro galáctico
            (SUN_POS + DVec3::new(5.0e4, -3.0e4, 1.0e4), 0.5),  // muito longe
            (SUN_POS, 0.01),                                    // recuar: de 1 AU para 0.01 pc
            (SUN_POS, AU_PC),                                   // já está na distância
        ];
        for (target, stop) in cases {
            for dt in [1.0 / 30.0, 1.0 / 144.0, 0.25] {
                let mut c = Controller::default();
                c.fly_to(target, stop);
                assert!(c.is_flying());
                let elapsed = run_flight(&mut c, dt, target, stop);
                assert!(elapsed >= 3.0 - 1e-9 && elapsed <= 5.0 + dt, "duração {elapsed} s (dt {dt})");
                let cam = *c.camera();
                let d = (cam.pos - target).length();
                assert!((d / stop - 1.0).abs() < 1e-6, "parou a {d}, pedido {stop}");
                assert!(cam.forward().dot((target - cam.pos).normalize()) > 1.0 - 1e-12, "não encara o alvo");
                assert_eq!(c.velocity(), DVec3::ZERO);
                assert!(!c.autopilot_active());
                // terminado o voo, fica parada
                let m = c.update(dt, &input());
                assert_eq!(m.now, cam);
                assert_eq!(m.shutter_open.pos, cam.pos);
            }
        }
    }

    #[test]
    fn flight_is_framerate_independent() {
        let target = SUN_POS + DVec3::new(30.0, -40.0, 12.0);
        let at = |fps: u32, seconds: f64| {
            let mut c = Controller::default();
            c.fly_to(target, 1.0e-4);
            for _ in 0..(seconds * fps as f64).round() as usize {
                c.update(1.0 / fps as f64, &input());
            }
            *c.camera()
        };
        for seconds in [0.5, 1.0, 2.0, 3.5] {
            let (a, b) = (at(30, seconds), at(240, seconds));
            let d = (a.pos - target).length();
            assert!((a.pos - b.pos).length() < 1e-9 * d + 1e-11, "t = {seconds}");
            assert!(quat_angle(a.orient, b.orient) < 1e-9);
        }
        // meio do caminho em log-distância na metade do tempo de viagem
        let mut c = Controller::default();
        c.fly_to(target, 1.0e-4);
        let d0 = (c.camera().pos - target).length();
        let Some(Autopilot::Flight(f)) = c.autopilot else { panic!() };
        let half = f.lead + 0.5 * (f.duration - f.lead);
        for _ in 0..16 {
            c.update(half / 16.0, &input());
        }
        let d = (c.camera().pos - target).length();
        assert!((d.ln() - 0.5 * (d0.ln() + (1.0e-4f64).ln())).abs() < 1e-6, "{d}");
    }

    #[test]
    fn flight_turns_before_it_moves() {
        // alvo atrás da câmera: o giro termina em ≤ turn_duration e a posição quase não muda antes
        let home = Camera::home();
        let target = home.pos - home.forward() * 10.0 + home.right() * 3.0;
        let mut c = Controller::default();
        c.fly_to(target, 0.01);
        let d0 = (home.pos - target).length();
        for _ in 0..30 {
            c.update(1.0 / 60.0, &input()); // 0.5 s = lead
        }
        assert!(((c.camera().pos - target).length() / d0 - 1.0).abs() < 1e-9, "andou antes da hora");
        assert!(c.camera().forward().angle_between(home.forward()) > 1.0, "já devia ter girado bastante");
        for _ in 0..31 {
            c.update(1.0 / 60.0, &input());
        }
        assert!(c.camera().forward().dot((target - c.camera().pos).normalize()) > 1.0 - 1e-12);
    }

    #[test]
    fn manual_input_cancels_flight() {
        let target = SUN_POS + DVec3::new(100.0, 0.0, 0.0);
        let cancels = [
            NavInput { translate: Vec3::new(0.0, 0.0, 0.01), ..input() },
            NavInput { look: Vec2::new(1e-4, 0.0), ..input() },
            NavInput { roll: -0.2, ..input() },
            NavInput { brake: true, ..input() },
        ];
        for inp in cancels {
            let mut c = Controller::default();
            c.fly_to(target, 1.0);
            for _ in 0..90 {
                c.update(1.0 / 60.0, &input());
            }
            assert!(c.is_flying() && c.current_speed() > 0.0);
            let before = *c.camera();
            c.update(1.0 / 60.0, &inp);
            assert!(!c.is_flying(), "{inp:?} devia cancelar");
            // sem tranco: a câmera não é lançada pela velocidade do voo
            assert!((c.camera().pos - before.pos).length() < 1e-3);
            assert!(c.current_speed() <= DEFAULT_SPEED);
        }
        // roda do mouse e boost não cancelam
        let mut c = Controller::default();
        c.fly_to(target, 1.0);
        c.update(1.0 / 60.0, &NavInput { speed_notches: 3.0, boost: true, ..input() });
        assert!(c.is_flying());
        c.cancel_autopilot();
        assert!(!c.is_flying());
    }

    #[test]
    fn look_at_turns_to_target() {
        let home = Camera::home();
        let target = home.pos + home.up() * 5.0 - home.forward() * 2.0;
        let mut c = Controller::default();
        c.look_at(target);
        assert!(c.autopilot_active() && !c.is_flying());
        // pode transladar durante o giro; ao terminar, encara o alvo da posição em que está
        let mut frames = 0;
        while c.autopilot_active() {
            c.update(1.0 / 60.0, &NavInput { translate: Vec3::new(1.0, 0.0, 0.0), ..input() });
            frames += 1;
            assert!(frames < 1000);
        }
        assert!((59..=62).contains(&frames), "giro durou {frames} quadros");
        assert!((c.camera().pos - home.pos).length() > 0.5);
        assert!(c.camera().forward().dot((target - c.camera().pos).normalize()) > 1.0 - 1e-12);
        // rotação manual cancela
        c.look_at(SUN_POS);
        c.update(1.0 / 60.0, &NavInput { look: Vec2::new(0.01, 0.0), ..input() });
        assert!(!c.autopilot_active());
        // alvos degenerados
        c.stop();
        let before = c.camera().orient;
        c.look_at(c.camera().pos);
        for _ in 0..8 {
            c.update(0.25, &input());
        }
        assert!(!c.autopilot_active());
        assert_eq!(c.camera().orient, before);
        c.look_at(DVec3::NAN);
        assert!(!c.autopilot_active());
    }

    #[test]
    fn go_home_and_teleport_leave_no_blur() {
        let mut c = Controller::default();
        for _ in 0..60 {
            c.update(1.0 / 60.0, &NavInput { translate: Vec3::new(0.3, 0.1, 1.0), look: Vec2::new(0.01, 0.02), boost: true, ..input() });
        }
        assert!(c.camera().pos != Camera::home().pos);
        c.go_home();
        assert_eq!(*c.camera(), Camera::home());
        assert_eq!(c.velocity(), DVec3::ZERO);
        let m = c.update(1.0 / 60.0, &input());
        assert_eq!(m.now, Camera::home());
        assert_eq!(m.shutter_open, Camera::home());
        // home: 1 AU do Sol, olhando para ele
        let cam = c.camera();
        assert!(((cam.pos - SUN_POS).length() / AU_PC - 1.0).abs() < 1e-9);
        assert!(cam.forward().dot((SUN_POS - cam.pos).normalize()) > 1.0 - 1e-12);
    }

    #[test]
    fn shutter_open_is_half_frame_back() {
        let mut c = Controller::default();
        let inp = NavInput { translate: Vec3::new(0.2, 0.0, 1.0), roll: 1.0, look: Vec2::new(0.01, 0.0), ..input() };
        let mut prev = *c.camera();
        for _ in 0..50 {
            let m = c.update(1.0 / 60.0, &inp);
            assert_eq!(m.now, *c.camera());
            assert!((m.shutter_open.pos - (prev.pos + m.now.pos) * 0.5).length() <= 1e-12 * prev.pos.length());
            let half = quat_angle(prev.orient, m.now.orient) * 0.5;
            assert!(half > 1e-3);
            assert!((quat_angle(m.shutter_open.orient, prev.orient) - half).abs() < 1e-12);
            assert!((quat_angle(m.shutter_open.orient, m.now.orient) - half).abs() < 1e-12);
            prev = m.now;
        }
        // dt = 0: nada se move e as duas câmeras coincidem
        let m = c.update(0.0, &inp);
        assert_eq!(m.now, prev);
        assert_eq!(m.shutter_open.pos, prev.pos);
    }

    #[test]
    fn no_nan_with_extreme_dt_and_inputs() {
        let bad = NavInput {
            translate: Vec3::new(f32::NAN, f32::INFINITY, -f32::INFINITY),
            roll: f32::NAN,
            look: Vec2::new(f32::INFINITY, f32::NAN),
            speed_notches: f32::NAN,
            boost: true,
            brake: false,
        };
        let busy = NavInput { translate: Vec3::new(1.0, -1.0, 1.0), roll: 1.0, look: Vec2::new(3.0, -2.0), boost: true, ..input() };
        let dts = [0.0, -1.0, 1e-300, 1e-9, 1.0 / 60.0, 10.0, 1e30, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
        let mut c = Controller::default();
        for round in 0..3 {
            for &dt in &dts {
                for inp in [&input(), &bad, &busy] {
                    let m = c.update(dt, inp);
                    assert_camera_valid(&m.now);
                    assert_camera_valid(&m.shutter_open);
                    assert!(c.velocity().is_finite() && c.speed().is_finite());
                }
            }
            // também durante voo e giro automáticos
            match round {
                0 => c.fly_to(SUN_POS, 0.0),
                1 => c.look_at(DVec3::ZERO),
                _ => {}
            }
        }
        // dt = 0 não altera nada (nem com entrada)
        let mut c = Controller::default();
        let before = *c.camera();
        let turning = NavInput { translate: Vec3::new(1.0, 0.0, 1.0), roll: 1.0, look: Vec2::new(0.2, 0.0), ..input() };
        for _ in 0..10 {
            let m = c.update(0.0, &turning);
            assert_eq!(m.now, before);
            assert_eq!(m.shutter_open, before);
        }
        // ... e o giro pedido com dt = 0 não se perde: é aplicado quando o tempo anda
        for _ in 0..400 {
            c.update(1.0 / 60.0, &input());
        }
        assert!((quat_angle(c.camera().orient, before.orient) - 2.0).abs() < 1e-6);

        // voos degenerados
        let mut c = Controller::default();
        for (target, stop) in [
            (c.camera().pos, 1.0e-6),        // em cima do alvo: recua
            (SUN_POS, 0.0),                  // parada zero
            (SUN_POS, -1.0),                 // parada negativa
            (SUN_POS, f64::NAN),             // parada inválida
            (SUN_POS, f64::INFINITY),
            (DVec3::splat(1.0e15), 1.0),     // além do limite do mundo
        ] {
            c.go_home();
            c.fly_to(target, stop);
            for _ in 0..40 {
                let m = c.update(0.25, &input());
                assert_camera_valid(&m.now);
                assert_camera_valid(&m.shutter_open);
            }
            assert!(!c.is_flying());
        }
        c.fly_to(DVec3::new(f64::NAN, 0.0, 0.0), 1.0);
        assert!(!c.is_flying());
        // em cima do alvo: termina a `stop` dele, olhando para ele
        let mut c = Controller::default();
        let target = c.camera().pos;
        c.fly_to(target, 1.0e-6);
        while c.is_flying() {
            c.update(0.1, &input());
        }
        assert!(((c.camera().pos - target).length() / 1.0e-6 - 1.0).abs() < 1e-3);
        assert!(c.camera().forward().dot((target - c.camera().pos).normalize()) > 1.0 - 1e-9);
    }

    #[test]
    fn slow_motion_near_sun_is_not_lost() {
        // 100 km/s perto do Sol: o passo por quadro (1.7 km) é menor que a resolução de f64 em
        // pc a 8 kpc do centro (~56 km), mas o deslocamento acumulado tem de aparecer.
        let mut c = Controller::default();
        c.set_speed(100.0 * KM_PC);
        let start = c.camera().pos;
        let frames = 60 * 20;
        for _ in 0..frames {
            c.update(1.0 / 60.0, &NavInput { translate: Vec3::new(0.0, 0.0, 1.0), ..input() });
        }
        let tau = c.tuning.accel_time;
        let expect_km = 100.0 * (20.0 - tau); // menos a rampa de aceleração
        let got_km = (c.camera().pos - start).length() / KM_PC;
        assert!((got_km - expect_km).abs() < 120.0, "andou {got_km} km, esperado {expect_km} km");
    }
}
