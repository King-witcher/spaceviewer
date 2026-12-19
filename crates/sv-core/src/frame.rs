use glam::{DMat3, DVec3};

/// Posição do Sol no referencial de mundo (pc). R0 = 8178 pc (GRAVITY 2019), z0 = +20.8 pc.
pub const SUN_POS: DVec3 = DVec3::new(-8178.0, 0.0, 20.8);

/// Raio solar em parsecs.
pub const RSUN_PC: f64 = 2.254_6e-8;
/// Unidade astronômica em parsecs.
pub const AU_PC: f64 = 4.848_137e-6;
/// Ano-luz em parsecs.
pub const LY_PC: f64 = 0.306_601_4;
/// Quilômetro em parsecs.
pub const KM_PC: f64 = 3.240_779e-14;

/// Matriz de rotação ICRS/J2000 equatorial cartesiano -> galáctico cartesiano.
/// `gal = EQ_TO_GAL * eq`. Linhas da matriz clássica (Hipparcos vol.1, eq. 1.5.11).
pub const EQ_TO_GAL: DMat3 = DMat3::from_cols(
    DVec3::new(-0.054_875_560_4, 0.494_109_427_9, -0.867_666_149_0),
    DVec3::new(-0.873_437_090_2, -0.444_829_630_0, -0.198_076_373_4),
    DVec3::new(-0.483_835_015_5, 0.746_982_244_5, 0.455_983_776_2),
);

/// Converte posição heliocêntrica equatorial cartesiana (pc, ICRS) para mundo.
pub fn equatorial_to_world(eq: DVec3) -> DVec3 {
    SUN_POS + EQ_TO_GAL * eq
}

/// Converte (ra, dec em radianos, distância em pc) para mundo.
pub fn radec_to_world(ra: f64, dec: f64, dist_pc: f64) -> DVec3 {
    let eq = DVec3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()) * dist_pc;
    equatorial_to_world(eq)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn galactic_center_direction() {
        // Sgr A*: ra=266.4168°, dec=-29.0078° deve apontar para +X.
        let p = radec_to_world(266.4168f64.to_radians(), (-29.0078f64).to_radians(), 1.0) - SUN_POS;
        assert!(p.x > 0.999, "{p:?}");
        // Polo norte galáctico: ra=192.8595°, dec=27.1283°
        let n = radec_to_world(192.8595f64.to_radians(), 27.1283f64.to_radians(), 1.0) - SUN_POS;
        assert!(n.z > 0.999, "{n:?}");
    }
}
