//! Luz não resolvida: a soma das estrelas fracas demais para serem desenhadas uma a uma.
//!
//! Regra de corte (exata em V): uma estrela é desenhada individualmente se e só se a sua
//! magnitude aparente V (com extinção, se a poeira estiver ligada) for ≤ `m_lim`; o resto entra
//! aqui. A radiância não resolvida ao longo de um raio é
//!
//! ```text
//! I_c = 1/(4π) ∫ ds Σ_pop ρ_pop(x(s)) · Λ_pop,c(M_corte(s)) · T_c(s)      [L☉V · pc⁻² · sr⁻¹]
//! M_corte(s) = m_lim − 5·log10(s/10) − A_V(s)          T_c(s) = 10^(−0.4 · k_c · A_V(s))
//! ```
//!
//! com Λ_pop(M) = luminosidade por estrela da população contando só as estrelas mais fracas que M
//! ([`Galaxy::faint_rgb_table`]), A_V(s) = ∫₀ˢ `dust_av_per_pc` e o raio recortado ao cubo raiz (as
//! estrelas só existem dentro dele; a poeira também só é contada dentro dele). Multiplicada por
//! `sv_core::photometry::exposure_scale(m_white)` e pelo ângulo sólido do pixel dá a energia do
//! pixel, na mesma unidade da energia das estrelas desenhadas.
//!
//! Layout da tabela/textura (`faint_rgb_table`): `N_POP` linhas × `FAINT_LUM_N` colunas, texel
//! `[pop · FAINT_LUM_N + i]`; coluna i ↔ M_V = `FAINT_LUM_MV_MIN` + i·`FAINT_LUM_MV_STEP`. Como
//! textura 2D (largura `FAINT_LUM_N`, altura `N_POP`, filtro LINEAR, CLAMP_TO_EDGE):
//! `u = ((M_corte − FAINT_LUM_MV_MIN)/FAINT_LUM_MV_STEP + 0.5)/FAINT_LUM_N`, `v = (pop + 0.5)/N_POP`.
//! Pontas: a coluna 0 (M_V = −12) contém TODA a luz (inclusive as raríssimas supergigantes mais
//! brilhantes que −12, ~1e−5 da luz da população jovem) e a última (M_V = +25) vale 0 (as estrelas mais
//! fracas do modelo têm M_V ≈ +20), de modo que o CLAMP_TO_EDGE dá "tudo" abaixo da primeira e
//! "nada" acima da última.

use glam::DVec3;
use sv_core::octree::ROOT_HALF;

use crate::model::{self, Model, DISK_HZ, DUST_NOISE_NORM, DUST_NOISE_S, N_DISK, N_POP};
use crate::popsyn::{FAINT_LUM_MV_MIN, FAINT_LUM_MV_STEP, FAINT_LUM_N, FAINT_TEFF_N};
use crate::Galaxy;

/// Lei de extinção de Cardelli, Clayton & Mathis (1989), trecho óptico/NIR (1.1 ≤ 1/λ ≤ 3.3 µm⁻¹):
/// A(λ)/A_V para o comprimento de onda `lambda_nm` e a razão seletiva `r_v`.
pub const fn ccm89(lambda_nm: f64, r_v: f64) -> f64 {
    let y = 1000.0 / lambda_nm - 1.82;
    let (y2, y3) = (y * y, y * y * y);
    let (y4, y5, y6, y7) = (y2 * y2, y2 * y3, y3 * y3, y3 * y2 * y2);
    let a = 1.0 + 0.17699 * y - 0.50447 * y2 - 0.02427 * y3 + 0.72085 * y4 + 0.01979 * y5 - 0.77530 * y6 + 0.32999 * y7;
    let b = 1.41338 * y + 2.28305 * y2 + 1.07233 * y3 - 5.38434 * y4 - 0.62251 * y5 + 5.30260 * y6 - 2.09002 * y7;
    a + b / r_v
}

/// Comprimentos de onda efetivos (nm) dos primários sRGB/Rec.709: os comprimentos de onda
/// DOMINANTES de R, G e B em relação ao branco D65 (a luz monocromática que, misturada ao
/// branco, reproduz a cromaticidade do primário). É a escolha natural para uma lei de extinção
/// por canal: o primário não tem espectro próprio, mas é assim que o olho o "localiza" no
/// espectro. Conferidos numericamente contra as CMFs do sv-core no teste `dominant_wavelengths`.
pub const EXT_LAMBDA_NM: [f64; 3] = [611.4, 549.1, 464.3];

/// Razões de extinção por canal sRGB linear, k_c = A_c/A_V: CCM89 com R_V = 3.1 (meio
/// interestelar difuso) em [`EXT_LAMBDA_NM`]. A transmissão do canal c é 10^(−0.4·k_c·A_V).
/// O verde fica em ~1 (549 nm ≈ λ_eff da banda V), o vermelho atenua ~11% menos e o azul ~23%
/// mais: é o avermelhamento interestelar. A média ponderada pela luminância (0.2126, 0.7152,
/// 0.0722) dá ~0.99, isto é, a luminância Y de uma fonte branca atenua praticamente como A_V.
pub const EXT_K_RGB: [f64; 3] = [ccm89(EXT_LAMBDA_NM[0], 3.1), ccm89(EXT_LAMBDA_NM[1], 3.1), ccm89(EXT_LAMBDA_NM[2], 3.1)];

/// ln(10)·0.4: converte magnitudes em profundidade óptica.
const MAG_TO_TAU: f64 = 0.921_034_037_197_618_3;
const INV_4PI: f64 = 1.0 / (4.0 * std::f64::consts::PI);

/// Passo da integração de referência: ds = clamp(REL·s, MIN, MAX) pc (s = distância à câmera).
const REF_REL_STEP: f64 = 0.02;
const REF_MIN_STEP: f64 = 0.25;
const REF_MAX_STEP: f64 = 16.0;

/// Passo adaptativo do laço rápido (o do GLSL), com k = `step_scale`:
/// ds = k · min(`RAY_EPS_S`·max(s + `RAY_S0`, |z| − `RAY_Z1`), `RAY_EPS_Z`·(|z| + `RAY_H0`)/|dir.z|,
/// `RAY_EPS_C`·(|x| + `RAY_RC0`)).
/// O 1º termo dá passos log-espaçados a partir da câmera (a tabela é função de log s e as
/// estruturas vistas de dentro têm escala ∝ distância); o 2º afina os passos ao chegar ao plano
/// do disco (quem vem de fora atravessa o disco com passos de uns 100 pc em vez de 1 kpc); o 3º
/// afina junto ao centro galáctico (bojo, escala de uns 400 pc). O `max(…, |z| − RAY_Z1)` solta o
/// 1º termo para uma câmera no halo, muito acima do disco, onde não há nada perto para resolver.
pub const RAY_S0: f64 = 24.0;
pub const RAY_H0: f64 = 150.0;
pub const RAY_RC0: f64 = 400.0;
pub const RAY_Z1: f64 = 3000.0;
pub const RAY_EPS_S: f64 = 0.12;
pub const RAY_EPS_Z: f64 = 0.5;
pub const RAY_EPS_C: f64 = 0.25;

/// Trecho [s_in, s_out] (pc, s ≥ 0) do raio `camera + s·dir` dentro do cubo raiz; `None` se não o
/// cruza. `dir` não precisa estar normalizado (s é medido em unidades de |dir|).
pub fn ray_root_span(camera: DVec3, dir: DVec3) -> Option<(f64, f64)> {
    let (mut s_in, mut s_out) = (0.0f64, f64::INFINITY);
    for a in 0..3 {
        let (o, d) = (camera[a], dir[a]);
        if d == 0.0 {
            if o.abs() >= ROOT_HALF {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((-ROOT_HALF - o) / d, (ROOT_HALF - o) / d);
        s_in = s_in.max(t0.min(t1));
        s_out = s_out.min(t0.max(t1));
    }
    (s_out > s_in).then_some((s_in, s_out))
}

/// Extinção A_V (mag) acumulada da câmera até a distância `s` ao longo de `dir` (unitário).
/// O mesmo que `extinction_av(camera, camera + s·dir)`.
pub fn optical_depth_av(camera: DVec3, dir: DVec3, s: f64) -> f64 {
    model::extinction_av(camera, camera + dir * s)
}

/// Λ_pop,rgb(M_corte): interpolação linear na tabela, como a amostragem bilinear da textura com
/// CLAMP_TO_EDGE no centro da linha da população.
#[inline(always)]
fn lookup(table: &[[f32; 4]], pop: usize, m_cut: f64) -> [f64; 3] {
    let x = ((m_cut - FAINT_LUM_MV_MIN) * (1.0 / FAINT_LUM_MV_STEP)).clamp(0.0, (FAINT_LUM_N - 1) as f64);
    let i = (x as usize).min(FAINT_LUM_N - 2);
    let t = x - i as f64;
    let (a, b) = (&table[pop * FAINT_LUM_N + i], &table[pop * FAINT_LUM_N + i + 1]);
    [
        a[0] as f64 + (b[0] as f64 - a[0] as f64) * t,
        a[1] as f64 + (b[1] as f64 - a[1] as f64) * t,
        a[2] as f64 + (b[2] as f64 - a[2] as f64) * t,
    ]
}

/// Média de exp(−|z|/h) no segmento z_a→z_b, dados e_a = exp(−|z_a|/h) e e_b = exp(−|z_b|/h).
/// Exata (inclusive quando o segmento cruza o plano); para segmentos quase horizontais usa a
/// média dos extremos (evita o cancelamento em f32). Igual a `gm_zavg` do GLSL.
#[inline(always)]
fn zavg(za: f64, zb: f64, ea: f64, eb: f64, h: f64) -> f64 {
    let dz = (zb - za).abs();
    if dz > 0.02 * h {
        let num = if za * zb < 0.0 { 2.0 - ea - eb } else { (ea - eb).abs() };
        h * num / dz
    } else {
        0.5 * (ea + eb)
    }
}

impl Galaxy {
    /// Luz fraca acumulada da população `pop` separada por temperatura: `FAINT_LUM_N` ×
    /// `FAINT_TEFF_N` valores, `[i · FAINT_TEFF_N + t]` = luminosidade V por estrela (L☉V) das
    /// estrelas mais fracas que M_V = `FAINT_LUM_MV_MIN` + i·`FAINT_LUM_MV_STEP` depositada no nó
    /// de temperatura `t` (os nós são as 256 entradas da LUT de cor do sv-core).
    pub fn faint_teff_table(&self, pop: usize) -> &[f32] {
        &self.pops[pop].faint_teff
    }

    /// Texels prontos da textura de luz não resolvida, para a LUT de cor dada (a de
    /// `sv_core::color::build_color_lut`: sRGB linear, Y = 1): `N_POP` linhas × `FAINT_LUM_N`
    /// colunas, `[pop · FAINT_LUM_N + i]`; rgb = luminosidade por estrela da população, já colorida,
    /// das estrelas mais fracas que o M_V da coluna i; a = a mesma em V (sem cor). Ver o layout e o
    /// mapeamento M_V → coordenada de textura na documentação do módulo.
    pub fn faint_rgb_table(&self, lut: &[[f32; 4]; 256]) -> Vec<[f32; 4]> {
        let mut out = vec![[0.0f32; 4]; N_POP * FAINT_LUM_N];
        for p in 0..N_POP {
            let cum = &self.pops[p].faint_teff;
            // a última coluna fica em 0: não há luz além de M_V = +25
            for i in 0..FAINT_LUM_N - 1 {
                let mut acc = [0.0f64; 4];
                for (w, c) in cum[i * FAINT_TEFF_N..(i + 1) * FAINT_TEFF_N].iter().zip(lut.iter()) {
                    let w = *w as f64;
                    acc[0] += w * c[0] as f64;
                    acc[1] += w * c[1] as f64;
                    acc[2] += w * c[2] as f64;
                    acc[3] += w;
                }
                out[p * FAINT_LUM_N + i] = acc.map(|v| v as f32);
            }
        }
        out
    }

    /// Luminosidade V total (L☉V) de todas as estrelas do modelo dentro do cubo raiz.
    pub fn total_lum_v(&self) -> f64 {
        let n = self.total_stars();
        (0..N_POP).map(|p| n[p] * self.pops[p].mean_lum_v).sum()
    }

    /// REFERÊNCIA em CPU da radiância não resolvida (sRGB linear, L☉V·pc⁻²·sr⁻¹) na direção `dir`
    /// vista de `camera`, para o corte `m_lim` (`f64::NEG_INFINITY` = toda a luz), com (`dust`) ou
    /// sem poeira; `table` = [`Galaxy::faint_rgb_table`]. Integra a fórmula do módulo com as funções
    /// de forma fechada [`crate::density`] e [`crate::dust_av_per_pc`] (as mesmas do espelho GLSL),
    /// regra do ponto médio em passos log-espaçados ds = clamp(0.02·s, 0.25, 16) pc — convergida
    /// (~0.1%), cara (~0.3–1 ms por raio): serve para validar o shader, não para tempo real.
    pub fn unresolved_radiance(&self, camera: DVec3, dir: DVec3, m_lim: f64, dust: bool, table: &[[f32; 4]]) -> [f64; 3] {
        let mut out = [[0.0; 3]];
        self.unresolved_radiance_multi(camera, dir, &[m_lim], dust, table, &mut out);
        out[0]
    }

    /// O mesmo que [`Galaxy::unresolved_radiance`] para vários `m_lims` de uma vez (a densidade e
    /// a poeira são avaliadas uma só vez por passo). `out[k]` recebe a radiância de `m_lims[k]`.
    pub fn unresolved_radiance_multi(&self, camera: DVec3, dir: DVec3, m_lims: &[f64], dust: bool, table: &[[f32; 4]], out: &mut [[f64; 3]]) {
        assert!(table.len() >= N_POP * FAINT_LUM_N && out.len() >= m_lims.len());
        out.iter_mut().for_each(|o| *o = [0.0; 3]);
        let m: &Model = &self.grid.model;
        let dir = dir.normalize_or_zero();
        let Some((s_in, s_out)) = ray_root_span(camera, dir) else { return };
        let mut s = s_in;
        let mut av = 0.0;
        while s < s_out {
            let ds = (REF_REL_STEP * s).clamp(REF_MIN_STEP, REF_MAX_STEP).min(s_out - s);
            if !(ds > 1e-9) {
                break;
            }
            let sm = s + 0.5 * ds;
            let p = camera + dir * sm;
            let rho = m.density(p);
            let dav = if dust { m.dust_av_per_pc(p) * ds } else { 0.0 };
            let av_mid = av + 0.5 * dav;
            let trans = if dust { EXT_K_RGB.map(|k| (-MAG_TO_TAU * k * av_mid).exp()) } else { [1.0; 3] };
            let base = -5.0 * (sm * 0.1).log10() - av_mid;
            for (o, &m_lim) in out.iter_mut().zip(m_lims) {
                let m_cut = m_lim + base;
                let mut e = [0.0; 3];
                for pop in 0..N_POP {
                    let l = lookup(table, pop, m_cut);
                    e[0] += rho[pop] * l[0];
                    e[1] += rho[pop] * l[1];
                    e[2] += rho[pop] * l[2];
                }
                for c in 0..3 {
                    o[c] += e[c] * trans[c] * ds;
                }
            }
            av += dav;
            s += ds;
        }
        out.iter_mut().for_each(|o| *o = o.map(|v| v * INV_4PI));
    }

    /// Transliteração em f64 do laço `gm_unresolved_radiance` do GLSL (o que o renderer vai rodar
    /// na GPU), para medir o seu erro contra a referência. Passo adaptativo (ver [`RAY_EPS_S`]),
    /// escalado por `step_scale` (1 = padrão; menor = mais passos), no máximo `max_steps` passos:
    /// quando o orçamento não bastaria, os passos que restam passam a crescer na razão geométrica
    /// que chega exatamente ao fim do raio (log-espaçados até lá; nenhuma luz é perdida e não há
    /// um último passo gigante com uma amostra só). Em cada passo as densidades de
    /// superfície dos discos, o bojo, o halo, a poeira e a tabela são avaliados num ponto
    /// (`jitter` ∈ [0, 1): fração do passo; 0.5 = ponto médio), o perfil vertical exp(−|z|/h) dos
    /// discos e da poeira é integrado ANALITICAMENTE no passo e emissão/absorção usam a solução
    /// exata do passo homogêneo, (T_a − T_b)/τ. Devolve (radiância, nº de passos dados).
    #[allow(clippy::too_many_arguments)]
    pub fn unresolved_radiance_fast(&self, camera: DVec3, dir: DVec3, m_lim: f64, dust: bool, table: &[[f32; 4]], step_scale: f64, max_steps: u32, jitter: f64) -> ([f64; 3], u32) {
        let m: &Model = &self.grid.model;
        let dir = dir.normalize_or_zero();
        let Some((s_in, s_out)) = ray_root_span(camera, dir) else { return ([0.0; 3], 0) };
        let (eps_s, eps_z, eps_c) = (RAY_EPS_S * step_scale, (RAY_EPS_Z * step_scale).min(0.9) / dir.z.abs().max(1e-6), RAY_EPS_C * step_scale);
        let mut s = s_in;
        let mut za = camera.z + dir.z * s_in;
        let mut ea: [f64; N_DISK] = std::array::from_fn(|p| (-za.abs() / DISK_HZ[p]).exp());
        let mut av = 0.0;
        let mut trans = [1.0f64; 3];
        let mut acc = [0.0f64; 3];
        let mut steps = 0;
        while steps < max_steps && s < s_out {
            steps += 1;
            let pa = camera + dir * s;
            let mut ds = (eps_s * (s + RAY_S0).max(za.abs() - RAY_Z1)).min(eps_z * (za.abs() + RAY_H0)).min(eps_c * (pa.length() + RAY_RC0));
            // orçamento: se os passos que restam, crescendo geometricamente, não chegariam ao fim
            // do raio, aumenta a razão (no último passo isto dá exatamente o resto do raio)
            let n_left = (max_steps - steps + 1) as f64;
            ds = ds.max((((s_out + RAY_S0) / (s + RAY_S0)).log2() / n_left).exp2() * (s + RAY_S0) - (s + RAY_S0));
            let rest = s_out - s;
            if ds > 0.75 * rest || steps == max_steps {
                ds = rest;
            }
            let sm = (s + ds * jitter).max(1e-6);
            let pm = camera + dir * sm;
            let zb = za + dir.z * ds;
            let eb: [f64; N_DISK] = std::array::from_fn(|p| (-zb.abs() / DISK_HZ[p]).exp());
            // braços avaliados uma vez por passo (estrelas e poeira)
            let r2 = pm.x * pm.x + pm.y * pm.y;
            let r = r2.sqrt();
            let (sp, sa) = (m.spiral(pm.x, pm.y, r), m.arm_mean_at(r));
            let surf = m.disk_surface_arms(pm.x, pm.y, r, &sp, &sa);
            let mut rho = [0.0; N_POP];
            for p in 0..N_DISK {
                rho[p] = surf[p] * zavg(za, zb, ea[p], eb[p], DISK_HZ[p]);
            }
            rho[4] = m.bulge(pm.x, pm.y, pm.z);
            rho[5] = m.halo(pm.x, pm.y, pm.z);
            let mut dav = 0.0;
            if dust {
                // poeira no plano e escala de altura local (com flare) no ponto do passo + nuvens próximas
                let (a, h) = m.dust_plane_arms(r2, r, sp[3], sa[3]);
                dav = (a * zavg(za, zb, (-za.abs() / h).exp(), (-zb.abs() / h).exp(), h) + m.dust_clouds(pm)) * ds;
                if dav > 1e-5 {
                    dav *= (DUST_NOISE_S * model::dust_noise(pm)).exp() * (1.0 / DUST_NOISE_NORM);
                }
            }
            let m_cut = m_lim - 5.0 * (sm * 0.1).log10() - (av + 0.5 * dav);
            let mut e = [0.0; 3];
            for pop in 0..N_POP {
                let l = lookup(table, pop, m_cut);
                e[0] += rho[pop] * l[0];
                e[1] += rho[pop] * l[1];
                e[2] += rho[pop] * l[2];
            }
            for c in 0..3 {
                let tau = MAG_TO_TAU * EXT_K_RGB[c] * dav;
                let tb = trans[c] * (-tau).exp();
                let w = if tau > 1e-3 { (trans[c] - tb) / tau } else { trans[c] * (1.0 - 0.5 * tau) };
                acc[c] += e[c] * w * ds;
                trans[c] = tb;
            }
            av += dav;
            s += ds;
            za = zb;
            ea = eb;
        }
        (acc.map(|v| v * INV_4PI), steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extinction_ratios() {
        // valores conhecidos da CCM89 (R_V = 3.1): A_B/A_V ≈ 1.32–1.34 (440 nm), A_R/A_V ≈ 0.75 (R de Johnson, 700 nm)
        assert!((ccm89(1000.0 / 1.82, 3.1) - 1.0).abs() < 1e-12);
        assert!((ccm89(440.0, 3.1) - 1.33).abs() < 0.02, "{}", ccm89(440.0, 3.1));
        assert!((ccm89(700.0, 3.1) - 0.75).abs() < 0.02, "{}", ccm89(700.0, 3.1));
        let k = EXT_K_RGB;
        assert!(k[0] < k[1] && k[1] < k[2] && (k[1] - 1.0).abs() < 0.02, "{k:?}");
        let y = 0.2126 * k[0] + 0.7152 * k[1] + 0.0722 * k[2];
        assert!((y - 1.0).abs() < 0.02, "k ponderado pela luminância = {y}");
        println!("EXT_K_RGB = {k:?}, média em Y = {y:.4}");
    }

    /// Os comprimentos de onda dominantes dos primários sRGB, das CMFs do sv-core.
    #[test]
    fn dominant_wavelengths() {
        let white = (0.3127, 0.3290);
        let prim = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)];
        for (c, &(px, py)) in prim.iter().enumerate() {
            let (dx, dy) = (px - white.0, py - white.1);
            // cruzamento do lugar espectral com a semirreta branco → primário (na faixa em que o
            // ajuste analítico das CMFs é confiável)
            let side = |l: f64| {
                let [x, y, z] = sv_core::color::cie_xyz_bar(l);
                let (cx, cy) = (x / (x + y + z) - white.0, y / (x + y + z) - white.1);
                (dx * cy - dy * cx, dx * cx + dy * cy)
            };
            let mut best = (0.0, 0.0);
            let mut l = 430.0;
            while l < 650.0 {
                let (a, b) = (side(l), side(l + 0.1));
                if a.1 > 0.0 && a.0 * b.0 <= 0.0 {
                    best = (0.0, l + 0.1 * a.0 / (a.0 - b.0));
                    break;
                }
                l += 0.1;
            }
            println!("primário {c}: λ dominante = {:.1} nm (constante {})", best.1, EXT_LAMBDA_NM[c]);
            assert!((best.1 - EXT_LAMBDA_NM[c]).abs() < 4.0, "primário {c}: {} nm", best.1);
        }
    }

    #[test]
    fn root_span() {
        let (a, b) = ray_root_span(DVec3::ZERO, DVec3::X).unwrap();
        assert!(a == 0.0 && (b - ROOT_HALF).abs() < 1e-9);
        let (a, b) = ray_root_span(DVec3::new(-100_000.0, 5.0, 3.0), DVec3::X).unwrap();
        assert!((a - (100_000.0 - ROOT_HALF)).abs() < 1e-6 && (b - (100_000.0 + ROOT_HALF)).abs() < 1e-6);
        assert!(ray_root_span(DVec3::new(-100_000.0, 5.0, 3.0), -DVec3::X).is_none());
        assert!(ray_root_span(DVec3::new(0.0, 0.0, 40_000.0), DVec3::X).is_none());
    }
}
