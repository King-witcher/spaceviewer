//! PRNG próprio e amostradores discretos. Nada aqui depende de crates externas: a sequência
//! gerada por uma semente é fixa para sempre (xoshiro256++ semeado por splitmix64).

/// xoshiro256++ (Blackman & Vigna). Período 2^256 − 1, ~1 ns por saída.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub const INV_2_32: f64 = 1.0 / 4_294_967_296.0;
const INV_2_53: f64 = 1.0 / 9_007_199_254_740_992.0;

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in &mut s {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            *v = mix64(z);
        }
        Rng { s }
    }

    /// Sub-fluxo independente `id` da mesma semente.
    pub fn stream(seed: u64, id: u64) -> Self {
        Rng::new(seed ^ mix64(id.wrapping_add(1).wrapping_mul(0xD6E8_FEB8_6659_FD93)))
    }

    #[inline(always)]
    pub fn next(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniforme em (0, 1), 53 bits.
    #[inline(always)]
    pub fn f64(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) * INV_2_53
    }

    /// Dois uniformes em (0, 1) de 32 bits cada, de uma única saída.
    #[inline(always)]
    pub fn pair(&mut self) -> (f64, f64) {
        let x = self.next();
        (((x >> 32) as f64 + 0.5) * INV_2_32, ((x & 0xFFFF_FFFF) as f64 + 0.5) * INV_2_32)
    }

    /// Aproximadamente normal padrão, limitada a ±3.46 (soma de 4 uniformes).
    pub fn gauss4(&mut self) -> f64 {
        let (a, b) = self.pair();
        let (c, d) = self.pair();
        (a + b + c + d - 2.0) * 1.732_050_807_568_877_2
    }
}

/// ln Γ(x) para x > 0 (série de Stirling com deslocamento).
fn ln_gamma(mut x: f64) -> f64 {
    let mut shift = 0.0;
    while x < 8.0 {
        shift += x.ln();
        x += 1.0;
    }
    let ix = 1.0 / x;
    let ix2 = ix * ix;
    (x - 0.5) * x.ln() - x + 0.918_938_533_204_672_7 + ix * (1.0 / 12.0 - ix2 * (1.0 / 360.0 - ix2 * (1.0 / 1260.0))) - shift
}

/// Amostra de Poisson(λ) exata: inversão para λ pequeno, PTRS (Hörmann 1993) para λ ≥ 10.
pub fn poisson(lam: f64, rng: &mut Rng) -> u64 {
    if !(lam > 0.0) {
        return 0;
    }
    if lam < 10.0 {
        let mut p = (-lam).exp();
        let mut cdf = p;
        let u = rng.f64();
        let mut k = 0u64;
        while u > cdf && k < 200 {
            k += 1;
            p *= lam / k as f64;
            cdf += p;
        }
        return k;
    }
    let slam = lam.sqrt();
    let loglam = lam.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.024_83 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.f64() - 0.5;
        let v = rng.f64();
        let us = 0.5 - u.abs();
        let kf = ((2.0 * a / us + b) * u + lam + 0.43).floor();
        if us >= 0.07 && v <= vr {
            return kf as u64;
        }
        if kf < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        if v.ln() + inv_alpha.ln() - (a / (us * us) + b).ln() <= -lam + kf * loglam - ln_gamma(kf + 1.0) {
            return kf as u64;
        }
    }
}

/// Binomial(n, p) exata para qualquer n (até ~1e11 e além): inversão sequencial quando
/// n·min(p, 1−p) < 12 e BTRS (Hörmann 1993, rejeição transformada) caso contrário.
pub fn binomial(n: u64, p: f64, rng: &mut Rng) -> u64 {
    if n == 0 || !(p > 0.0) {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    let (q, flip) = if p > 0.5 { (1.0 - p, true) } else { (p, false) };
    let nf = n as f64;
    let mean = nf * q;
    let k = if mean < 12.0 {
        // inversão: P(0) = (1−q)^n, P(k+1) = P(k)·r·(n−k)/(k+1)
        let r = q / (1.0 - q);
        let mut pk = (nf * (-q).ln_1p()).exp();
        let mut u = rng.f64();
        let mut k = 0u64;
        while u > pk && k < n && k < 400 {
            u -= pk;
            pk *= r * (nf - k as f64) / (k as f64 + 1.0);
            k += 1;
        }
        k
    } else {
        let spq = (mean * (1.0 - q)).sqrt();
        let b = 1.15 + 2.53 * spq;
        let a = -0.0873 + 0.0248 * b + 0.01 * q;
        let c = mean + 0.5;
        let vr = 0.92 - 4.2 / b;
        let alpha = (2.83 + 5.1 / b) * spq;
        let lpq = (q / (1.0 - q)).ln();
        let m = ((nf + 1.0) * q).floor();
        let h = ln_gamma(m + 1.0) + ln_gamma(nf - m + 1.0);
        loop {
            let u = rng.f64() - 0.5;
            let v = rng.f64();
            let us = 0.5 - u.abs();
            let kf = ((2.0 * a / us + b) * u + c).floor();
            if us >= 0.07 && v <= vr {
                break kf as u64;
            }
            if kf < 0.0 || kf > nf {
                continue;
            }
            let lv = (v * alpha / (a / (us * us) + b)).ln();
            if lv <= h - ln_gamma(kf + 1.0) - ln_gamma(nf - kf + 1.0) + (kf - m) * lpq {
                break kf as u64;
            }
        }
    };
    let k = k.min(n);
    if flip { n - k } else { k }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisson_moments() {
        let mut rng = Rng::new(1);
        for lam in [0.01, 0.7, 3.0, 9.9, 10.1, 37.0, 1234.5, 3.0e6, 7.0e9] {
            let n = 200_000;
            let (mut s, mut s2) = (0.0, 0.0);
            for _ in 0..n {
                let d = poisson(lam, &mut rng) as f64 - lam;
                s += d;
                s2 += d * d;
            }
            let (mean, var) = (s / n as f64, s2 / n as f64);
            assert!(mean.abs() < 5.0 * (lam / n as f64).sqrt(), "λ={lam}: média {mean}");
            assert!((var / lam - 1.0).abs() < 0.03, "λ={lam}: variância {var}");
        }
    }

    #[test]
    fn binomial_moments() {
        let mut rng = Rng::new(2);
        for &(n, p) in &[(1u64, 0.3), (17, 0.5), (20, 0.02), (100, 0.11), (100, 0.93), (1000, 0.5), (5000, 0.001), (1_000_000, 0.25), (70_000_000_000, 0.125), (70_000_000_000, 1.0e-10), (3_000_000, 0.999_999)] {
            let reps = 200_000;
            let (mu, var) = (n as f64 * p, n as f64 * p * (1.0 - p));
            let (mut s, mut s2) = (0.0, 0.0);
            for _ in 0..reps {
                let k = binomial(n, p, &mut rng);
                assert!(k <= n);
                let d = k as f64 - mu;
                s += d;
                s2 += d * d;
            }
            assert!((s / reps as f64).abs() < 5.0 * (var / reps as f64).sqrt(), "n={n} p={p}: média {}", s / reps as f64 + mu);
            assert!((s2 / reps as f64 / var - 1.0).abs() < 0.03, "n={n} p={p}: variância {} × {var}", s2 / reps as f64);
        }
        assert_eq!(binomial(0, 0.5, &mut rng), 0);
        assert_eq!(binomial(9, 0.0, &mut rng), 0);
        assert_eq!(binomial(9, 1.0, &mut rng), 9);
    }

    #[test]
    fn binomial_small_is_exact_distribution() {
        // n = 20, p = 0.3: frequências contra a pmf exata
        let mut rng = Rng::new(3);
        let (n, p, reps) = (20u64, 0.3f64, 400_000);
        let mut hist = [0u32; 21];
        for _ in 0..reps {
            hist[binomial(n, p, &mut rng) as usize] += 1;
        }
        let mut pmf = (1.0 - p).powi(20);
        let mut chi2 = 0.0;
        for k in 0..=20usize {
            let e = pmf * reps as f64;
            if e > 5.0 {
                chi2 += (hist[k] as f64 - e).powi(2) / e;
            }
            pmf *= p / (1.0 - p) * (20 - k) as f64 / (k as f64 + 1.0);
        }
        assert!(chi2 < 50.0, "χ² = {chi2}");
    }
}
