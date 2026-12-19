//! Fração da luz V da galáxia que vem de estrelas desenhadas individualmente, em função da
//! distância e da magnitude limite: mostra quanto brilho se perde sem a luz não resolvida.
use sv_galaxy::{Galaxy, N_POP};

fn main() {
    let g = Galaxy::new(Vec::new(), f64::NEG_INFINITY);
    let n = g.total_stars();
    let total: f64 = (0..N_POP).map(|p| n[p] * g.mean_lum_fainter_than(p, -12.0)).sum();
    println!("luminosidade V total: {total:.3e} L☉V");
    println!("{:>10} {:>8} {:>8} {:>14}", "dist (pc)", "m_lim", "M_corte", "luz desenhada");
    for &m_lim in &[11.1, 13.8, 16.0] {
        for &d in &[100.0, 1000.0, 8000.0, 30000.0, 100000.0, 300000.0] {
            let m_cut = m_lim - 5.0 * (d / 10.0f64).log10();
            let faint: f64 = (0..N_POP).map(|p| n[p] * g.mean_lum_fainter_than(p, m_cut)).sum();
            println!("{d:>10.0} {m_lim:>8.1} {m_cut:>8.2} {:>13.2}%", 100.0 * (1.0 - faint / total));
        }
    }
}
