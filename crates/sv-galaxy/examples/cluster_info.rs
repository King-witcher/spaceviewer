//! Idade mediana das estrelas jovens por banda e nível do agrupamento.
use sv_core::octree::{band_bright_mag, band_faint_mag};
use sv_galaxy::{model::POP_THIN_YOUNG, Galaxy, N_BANDS};
fn main() {
    let g = Galaxy::new(vec![], f64::NEG_INFINITY);
    let t = g.population(POP_THIN_YOUNG);
    let lv = g.cluster_levels();
    for b in 0..N_BANDS {
        let size = 65536.0 / (1u64 << lv[b]) as f64;
        println!("banda {b:2} M_V {:5.1}..{:5.1}: fração {:.2e} idade mediana {:7.1} Myr  nível {:2} ({} pc)", band_bright_mag(b as u8), band_faint_mag(b as u8), t.frac[b], t.band_age[b] * 1e3, lv[b], if lv[b] > 0 { format!("{size:.0}") } else { "-".into() });
    }
}
