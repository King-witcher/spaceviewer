use glam::{DMat3, DQuat, DVec3, Mat3};
use sv_core::frame::{AU_PC, SUN_POS};

/// Distância ao Sol da posição "home" (1 AU).
pub const HOME_DISTANCE_PC: f64 = AU_PC;

/// Câmera: posição de mundo (pc, `f64`) e orientação câmera→mundo.
///
/// Espaço da câmera: +X direita, +Y cima, −Z frente.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Posição de mundo (pc).
    pub pos: DVec3,
    /// Rotação câmera→mundo (unitária).
    pub orient: DQuat,
}

impl Default for Camera {
    fn default() -> Self {
        Camera::home()
    }
}

impl Camera {
    pub fn new(pos: DVec3, orient: DQuat) -> Camera {
        Camera { pos, orient: normalize_or_identity(orient) }
    }

    /// Posição "home": a 1 AU do Sol, do lado oposto ao centro galáctico, olhando para o Sol —
    /// que fica então exatamente à frente do centro da Via Láctea —, com o polo norte galáctico
    /// para cima (a faixa da Via Láctea cruza a tela na horizontal).
    pub fn home() -> Camera {
        Camera::looking_at(SUN_POS - DVec3::X * HOME_DISTANCE_PC, SUN_POS, DVec3::Z)
    }

    /// Câmera em `pos` olhando para `target`, com `up_hint` definindo "para cima" (não precisa
    /// ser perpendicular à direção de visada; se for paralelo ou inválido, usa-se outro eixo).
    /// Se `target == pos`, olha para +X.
    pub fn looking_at(pos: DVec3, target: DVec3, up_hint: DVec3) -> Camera {
        let f = (target - pos).try_normalize().unwrap_or(DVec3::X);
        let mut r = f.cross(up_hint);
        if !r.is_finite() || r.length_squared() <= 1e-24 {
            // up_hint paralelo à visada: escolhe o eixo de mundo mais perpendicular
            let alt = if f.z.abs() < 0.9 { DVec3::Z } else { DVec3::Y };
            r = f.cross(alt);
        }
        let r = r.normalize();
        let u = r.cross(f);
        Camera { pos, orient: normalize_or_identity(DQuat::from_mat3(&DMat3::from_cols(r, u, -f))) }
    }

    /// Direção de visada (mundo, unitária).
    pub fn forward(&self) -> DVec3 {
        self.orient * DVec3::NEG_Z
    }

    /// Direita da câmera (mundo, unitária).
    pub fn right(&self) -> DVec3 {
        self.orient * DVec3::X
    }

    /// "Para cima" da câmera (mundo, unitária).
    pub fn up(&self) -> DVec3 {
        self.orient * DVec3::Y
    }

    /// Rotação mundo→câmera em `f32`, para o renderer: `p_cam = view_rotation() * (p_mundo − pos)`.
    /// (A subtração da posição deve ser feita em `f64` antes de converter.)
    pub fn view_rotation(&self) -> Mat3 {
        DMat3::from_quat(self.orient).transpose().as_mat3()
    }

    /// Câmera intermediária: posição por interpolação linear e orientação por slerp (caminho
    /// mais curto). `t = 0` → `self`, `t = 1` → `other`.
    pub fn interpolate(&self, other: &Camera, t: f64) -> Camera {
        // orientações idênticas ficam bit a bit iguais (o slerp renormaliza e pode mexer no último bit)
        let orient =
            if self.orient == other.orient { self.orient } else { normalize_or_identity(self.orient.slerp(other.orient, t)) };
        Camera { pos: self.pos.lerp(other.pos, t), orient }
    }

    /// Orientação que encara `target` a partir da orientação atual pelo menor giro possível
    /// (sem "endireitar" o roll: não há chão). Se `target` coincide com a posição, devolve a
    /// orientação atual; se está exatamente atrás, gira 180° em torno do eixo "cima" da câmera.
    pub fn orientation_facing(&self, target: DVec3) -> DQuat {
        let Some(dir) = (target - self.pos).try_normalize() else { return self.orient };
        let f = self.forward();
        let arc = if f.dot(dir) < -0.999_999 {
            DQuat::from_axis_angle(self.up(), std::f64::consts::PI)
        } else {
            DQuat::from_rotation_arc(f, dir)
        };
        normalize_or_identity(arc * self.orient)
    }
}

/// Ângulo (rad) entre duas orientações, preciso também para ângulos minúsculos
/// (`DQuat::angle_between` usa acos e tem piso de ruído de ~3e-8 rad).
#[cfg(test)]
pub(crate) fn quat_angle(a: DQuat, b: DQuat) -> f64 {
    let d = a.conjugate() * b;
    2.0 * d.xyz().length().atan2(d.w.abs())
}

pub(crate) fn normalize_or_identity(q: DQuat) -> DQuat {
    let len2 = q.length_squared();
    if len2.is_finite() && len2 > 1e-30 {
        q * len2.sqrt().recip()
    } else {
        DQuat::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_faces_sun_and_galactic_center() {
        let c = Camera::home();
        assert!(((c.pos - SUN_POS).length() / AU_PC - 1.0).abs() < 1e-9);
        assert!((c.forward() - DVec3::X).length() < 1e-12);
        assert!((c.up() - DVec3::Z).length() < 1e-12);
        // mão direita: direita = frente × cima = X × Z = −Y
        assert!((c.right() - DVec3::NEG_Y).length() < 1e-12);
        assert_eq!(Camera::default(), c);
    }

    #[test]
    fn view_rotation_maps_world_to_camera() {
        let c = Camera::looking_at(DVec3::new(1.0, 2.0, 3.0), DVec3::new(-4.0, 0.5, 9.0), DVec3::Z);
        let v = c.view_rotation();
        let cam = |w: DVec3| v * w.as_vec3();
        assert!((cam(c.forward()) - glam::Vec3::NEG_Z).length() < 1e-6);
        assert!((cam(c.right()) - glam::Vec3::X).length() < 1e-6);
        assert!((cam(c.up()) - glam::Vec3::Y).length() < 1e-6);
        // o alvo aparece bem no centro, à frente
        let t = cam((DVec3::new(-4.0, 0.5, 9.0) - c.pos).normalize());
        assert!(t.z < -0.999_999 && t.x.abs() < 1e-6 && t.y.abs() < 1e-6);
    }

    #[test]
    fn looking_at_degenerate_cases() {
        for (target, up) in [
            (DVec3::new(0.0, 0.0, 5.0), DVec3::Z),     // up paralelo à visada
            (DVec3::new(0.0, 0.0, -5.0), DVec3::Z),    // antiparalelo
            (DVec3::ZERO, DVec3::Z),                   // alvo == posição
            (DVec3::new(1.0, 0.0, 0.0), DVec3::ZERO),  // up nulo
            (DVec3::new(1.0, 0.0, 0.0), DVec3::NAN),   // up inválido
        ] {
            let c = Camera::looking_at(DVec3::ZERO, target, up);
            assert!(c.orient.is_finite() && (c.orient.length() - 1.0).abs() < 1e-12, "{target:?} {up:?}");
            if target != DVec3::ZERO {
                assert!((c.forward() - target.normalize()).length() < 1e-9);
            }
        }
    }

    #[test]
    fn orientation_facing_minimal_turn() {
        let c = Camera::home();
        // alvo à frente: nada muda
        assert!(quat_angle(c.orientation_facing(SUN_POS), c.orient) < 1e-9);
        // alvo à direita: giro de 90° que mantém o "cima"
        let q = c.orientation_facing(c.pos + c.right());
        let turned = Camera::new(c.pos, q);
        assert!((turned.forward() - c.right()).length() < 1e-9);
        assert!((turned.up() - c.up()).length() < 1e-9);
        // alvo exatamente atrás: 180° em torno do "cima"
        let q = c.orientation_facing(c.pos - c.forward());
        let back = Camera::new(c.pos, q);
        assert!((back.forward() + c.forward()).length() < 1e-9);
        assert!((back.up() - c.up()).length() < 1e-9);
        // alvo na própria posição
        assert_eq!(c.orientation_facing(c.pos), c.orient);
    }

    #[test]
    fn interpolate_midpoint() {
        let a = Camera::new(DVec3::ZERO, DQuat::IDENTITY);
        let b = Camera::new(DVec3::new(2.0, 0.0, 0.0), DQuat::from_rotation_y(1.0));
        let m = a.interpolate(&b, 0.5);
        assert_eq!(m.pos, DVec3::new(1.0, 0.0, 0.0));
        assert!(quat_angle(m.orient, DQuat::from_rotation_y(0.5)) < 1e-12);
        // câmeras idênticas: o ponto médio é idêntico bit a bit
        let h = Camera::home();
        assert_eq!(h.interpolate(&h, 0.5), h);
        assert_eq!(a.interpolate(&b, 0.0).pos, a.pos);
    }
}
