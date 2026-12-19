// PSF FÍSICA do modo telescópio no passe brilhante (star_bright.*, near.*, star_bright_cull.comp).
// O modelo (pupila tipo HST, |FFT|² policromática, picos de Babinet, asas de Airy, halo de
// espalhamento) é calculado na CPU em src/psf.rs; aqui só se avalia. Tudo em frações da energia do
// canal, em pixels de tela:
//   textura u_psf (disco ρ < R_t): PSF de difração já convoluída com o pixel (valor = fração no
//     pixel cujo centro está em d), RGB;
//   asas radiais (ρ ≥ R_t): B_c ρ⁻³ por px²;
//   picos além de R_t (4 braços na direção θ + k·90°): densidade linear D_c/(1 + (r/r1_c)²) por
//     px, linha de 1 px (caixa, cobertura por área);
//   halo (todo ρ): H_c (1 + (ρ/ρ_h)²)^(−α/2) por px².
// Desenho: a parte 0 (quad) cobre o disco da textura até R_ns, onde o que está FORA das faixas dos
// picos (meia-largura h em volta dos eixos) cai abaixo do corte, mais asas e halo; cada braço tem
// dois retângulos finos: a faixa da textura de a0 = max(R_ns, 3) até onde o pico da textura cai
// abaixo do corte (partes 1..4) e a linha analítica de R_t até ℓ_c (partes 5..8, 2 px de largura).
// Assim o custo de um pico longo é o de uma linha, não o de um quad do tamanho dele.
// O SENSOR acumula a energia física (só a tela recorta no branco): cada parte é truncada onde o
// pixel cairia abaixo do corte U.fx1.w e a energia das truncagens vai para o centro (splat bilinear
// 2×2, já saturado), então a soma no alvo HDR é a energia da estrela. Entre E0 e 4·E0 a PSF entra
// misturada ao kernel compacto (psf_beta), para a passagem do caminho de pontos (kernel compacto)
// para a PSF ser contínua.
#ifndef SV_PSF_GLSL
#define SV_PSF_GLSL

#include "fx.glsl"

layout(set = 0, binding = 9) uniform sampler2D u_psf;

const int PSF_TAB = 64;
// Tabelas em U.psf_tab: [0, 64) envoltória fora das faixas, [64, 128) energia no disco,
// [128, 192) envoltória nas faixas, [192, 256) energia nas faixas com a ≥ ρ_k.
const int PSF_ENV_NS = 0;
const int PSF_EE = 64;
const int PSF_ENV_SP = 128;
const int PSF_EE_SP = 192;

// U.psf[0] = (R_t, passo da textura px, nº de texels, ρ_h px); [1] = (cos θ, sin θ, α, (TAB − 1)/R_t);
// [2] = B_c; [3] = D_c; [4] = r1_c (px); [5] = (H_c, meia-largura das faixas h).
float psf_rt() {
    return U.psf[0].x;
}

float psf_hw() {
    return U.psf[5].w;
}

// Peso da PSF física (o resto vai para o kernel compacto): 0 em E0, 1 a partir de 4·E0.
float psf_beta(float emax) {
    return clamp(0.5 * log2(max(emax, 1e-30) / U.fx0.y), 0.0, 1.0);
}

struct PsfR {
    float tex;   // disco da parte 0 (R_ns)
    float sp0;   // início das faixas dos braços na textura (a0)
    float sp1;   // fim das faixas (≤ R_t; ≤ a0 = nada)
    float rad;   // asas ρ⁻³ (0 = nada além de R_t)
    float halo;
    vec3 spike;  // comprimento da linha analítica por canal (≤ R_t = nada)
};

// Menor k em [0, PSF_TAB] com e·tabela[base + k] < corte (a tabela não cresce com k).
float psf_search(vec3 e, int base, float cut) {
    int lo = 0;
    int hi = PSF_TAB;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (max3(e * U.psf_tab[base + mid].rgb) < cut) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return min(float(lo) / U.psf[1].w, psf_rt());
}

vec3 psf_spike_len(vec3 e) {
    vec3 y = e * U.psf[3].rgb / U.fx1.w;
    return min(U.psf[4].rgb * sqrt(max(y - 1.0, vec3(0.0))), vec3(U.fx2.w));
}

PsfR psf_radii(vec3 e) {
    PsfR r;
    float cut = U.fx1.w;
    float rt = psf_rt();
    r.tex = psf_search(e, PSF_ENV_NS, cut);
    r.sp0 = max(r.tex, 3.0);
    r.sp1 = psf_search(e, PSF_ENV_SP, cut);
    float rr = pow(max3(e * U.psf[2].rgb) / cut, 1.0 / 3.0);
    r.rad = rr > rt ? rr : 0.0;
    vec3 x = e * U.psf[5].rgb / cut;
    vec3 rh = U.psf[0].w * sqrt(max(pow(max(x, vec3(1e-30)), vec3(2.0 / U.psf[1].z)) - 1.0, vec3(0.0)));
    r.halo = max(rh.r, max(rh.g, rh.b));
    r.spike = psf_spike_len(e);
    return r;
}

// Integral (por canal) da densidade de um braço entre r = lo e r = hi.
vec3 psf_spike_int(vec3 lo, vec3 hi) {
    vec3 r1 = U.psf[4].rgb;
    return U.psf[3].rgb * r1 * (atan(hi / r1) - atan(lo / r1));
}

vec3 psf_table(int base, float rho) {
    float kf = rho * U.psf[1].w;
    int k0 = min(int(kf), PSF_TAB - 2);
    return mix(U.psf_tab[base + k0].rgb, U.psf_tab[base + k0 + 1].rgb, clamp(kf - float(k0), 0.0, 1.0));
}

bool psf_has_strip(PsfR r) {
    return r.sp1 > r.sp0;
}

bool psf_has_line(PsfR r) {
    return max(r.spike.r, max(r.spike.g, r.spike.b)) > psf_rt();
}

bool psf_has_arms(PsfR r) {
    return psf_has_strip(r) || psf_has_line(r);
}

// Fração da energia que as partes truncadas desenham (por canal). `arms` = os braços são desenhados
// (decisão da seleção, star_bright_cull.comp; sem eles a energia das faixas e linhas vai ao centro).
vec3 psf_drawn(PsfR r, bool arms) {
    float rt = psf_rt();
    vec3 d = psf_table(PSF_EE, r.tex);
    if (r.rad > rt) {
        d += 2.0 * PI * U.psf[2].rgb * (1.0 / rt - 1.0 / r.rad);
    }
    if (arms) {
        if (psf_has_strip(r)) {
            d += psf_table(PSF_EE_SP, r.sp0) - psf_table(PSF_EE_SP, r.sp1);
        }
        d += 4.0 * psf_spike_int(vec3(rt), max(r.spike, vec3(rt)));
    }
    float alpha = U.psf[1].z;
    float rh = U.psf[0].w;
    vec3 fh = U.psf[5].rgb * (2.0 * PI * rh * rh / (alpha - 2.0));
    d += fh * (1.0 - pow(1.0 + (r.halo / rh) * (r.halo / rh), 1.0 - 0.5 * alpha));
    return d;
}

float psf_core_reach(PsfR r) {
    return max(max(r.tex, r.rad), max(r.halo, 1.5));
}

float psf_reach(PsfR r) {
    return max(psf_core_reach(r), max(r.sp1, max(r.spike.r, max(r.spike.g, r.spike.b))));
}

// Direção do braço k (0..3): θ, θ + 90°, θ + 180°, θ + 270° (a mesma ordem de src/psf.rs).
vec2 psf_dir(int k) {
    vec2 u = U.psf[1].xy;
    vec2 v = (k & 1) == 0 ? u : vec2(-u.y, u.x);
    return (k & 2) == 0 ? v : -v;
}

vec3 psf_tex(vec2 d) {
    float n = U.psf[0].z;
    return texture(u_psf, (d / U.psf[0].y + 0.5 * n) / n).rgb;
}

// Parte 0 num deslocamento d (centro do pixel − centro da estrela). radii = (R_ns, r_rad, r_halo).
vec3 psf_point(vec2 d, vec4 radii) {
    float rho = length(d);
    vec3 v = vec3(0.0);
    if (rho < radii.x) {
        v += psf_tex(d);
    } else if (rho >= psf_rt() && rho < radii.y) {
        v += U.psf[2].rgb / (rho * rho * rho);
    }
    if (rho < radii.z) {
        float q = rho / U.psf[0].w;
        v += U.psf[5].rgb * pow(1.0 + q * q, -0.5 * U.psf[1].z);
    }
    return v;
}

int psf_taps(vec2 T) {
    return clamp(int(length(T) / 0.5) + 1, 1, 48);
}

// Parte 0 no fragmento: média de K cópias ao longo do rastro T. fx.a = (centro, T),
// fx.b.rgb = energia da PSF, fx.c.xyz = (R_ns, r_rad, r_halo); miss = energia que falta (centro).
vec3 psf_eval(vec2 frag, FxV fx, vec3 miss) {
    vec3 e = fx.b.rgb;
    if (!(max3(e) > 0.0)) {
        return vec3(0.0);
    }
    vec2 T = fx.a.zw;
    int K = psf_taps(T);
    vec3 acc = vec3(0.0);
    for (int j = 0; j < K; j++) {
        vec2 d = frag - (fx.a.xy + T * ((float(j) + 0.5) / float(K) - 0.5));
        acc += e * psf_point(d, fx.c) + miss * (max(1.0 - abs(d.x), 0.0) * max(1.0 - abs(d.y), 0.0));
    }
    return acc / float(K);
}

// Braço no fragmento: fx.a = (centro, T), fx.b = (energia da PSF, a0), fx.c = (direção, a1, linha).
// Faixa da textura (a0 ≤ a < a1, |q| < h; média de K cópias ao longo do rastro) + linha analítica
// além de R_t (coluna exata no eixo maior, caixa de 1 px no menor, alargadas pelo rastro, como os
// raios de fx.glsl).
vec3 psf_spike_eval(vec2 frag, FxV v) {
    vec2 u = v.c.xy;
    vec2 nrm = vec2(-u.y, u.x);
    vec3 e = v.b.rgb;
    vec2 T = v.a.zw;
    float rt = psf_rt();
    vec3 acc = vec3(0.0);
    float a0 = v.b.w;
    float a1 = v.c.z;
    if (a1 > a0) {
        int K = psf_taps(T);
        vec3 s = vec3(0.0);
        for (int j = 0; j < K; j++) {
            vec2 d = frag - (v.a.xy + T * ((float(j) + 0.5) / float(K) - 0.5));
            float a = dot(d, u);
            if (a >= a0 && a < a1 && abs(dot(d, nrm)) < psf_hw()) {
                s += psf_tex(d);
            }
        }
        acc += e * s / float(K);
    }
    vec3 l = psf_spike_len(e);
    if (v.c.w > 0.0) {
        vec2 d = frag - v.a.xy;
        bool sw = abs(u.y) > abs(u.x);
        float um = sw ? u.y : u.x;
        float uq = sw ? u.x : u.y;
        float P = sw ? d.y : d.x;
        float Q = sw ? d.x : d.y;
        float Tm = sw ? T.y : T.x;
        float Tq = sw ? T.x : T.y;
        float sl = uq / um;
        float w = 1.0 + abs(Tq - sl * Tm);
        float cross_w = clamp(0.5 * (w + 1.0) - abs(Q - P * sl), 0.0, 1.0) / w;
        if (cross_w > 0.0) {
            float hm = 0.5 * abs(Tm);
            float r1 = (P - 0.5 - hm) / um;
            float r2 = (P + 0.5 + hm) / um;
            vec3 lt = max(l, vec3(rt));
            vec3 lo = clamp(vec3(min(r1, r2)), vec3(rt), lt);
            vec3 hi = clamp(vec3(max(r1, r2)), vec3(rt), lt);
            acc += e * psf_spike_int(lo, hi) * (cross_w / (1.0 + 2.0 * hm));
        }
    }
    return acc;
}

// Montagem no VS da parte `part` (0 = disco/asas/halo, 1..4 = faixas dos braços, 5..8 = linhas) para
// a energia de PSF e. `arms` = os braços desta estrela são desenhados (o draw dos braços só tem as
// estrelas que a seleção marcou; a parte 0 usa a mesma marca para a energia que falta).
// Parte 0: v = (centro, T | e, 0 | R_ns, r_rad, r_halo, 0), miss = energia que falta (centro) e
// reach = alcance (o chamador monta o quad junto com o kernel compacto). Braço: v e pos (vértice);
// devolve false se o braço não aparece.
bool psf_part(int part, vec2 corner, vec3 e, bool arms, vec2 px_open, vec2 px_now, out FxV v, out vec3 miss, out float reach, out vec2 pos) {
    PsfR r = psf_radii(e);
    v.a = vec4(0.5 * (px_open + px_now), px_now - px_open);
    miss = vec3(0.0);
    reach = 0.0;
    pos = vec2(0.0);
    if (part == 0) {
        v.b = vec4(e, 0.0);
        v.c = vec4(r.tex, r.rad, r.halo, 0.0);
        miss = e * (1.0 - psf_drawn(r, arms));
        reach = psf_core_reach(r);
        return true;
    }
    // Partes 1..4: faixas da textura (largas e curtas); 5..8: linhas analíticas (finas e longas),
    // em quads separados para a linha não herdar a largura da faixa.
    vec2 u = psf_dir((part - 1) & 3);
    bool strip = arms && part <= 4 && psf_has_strip(r);
    bool line = arms && part > 4 && psf_has_line(r);
    v.b = vec4(e, r.sp0);
    v.c = vec4(u, strip ? r.sp1 : 0.0, line ? 1.0 : 0.0);
    if (!strip && !line) {
        return false;
    }
    float tl = length(v.a.zw);
    float a_lo = (strip ? r.sp0 : psf_rt()) - 1.5 - 0.5 * tl;
    float a_hi = (strip ? r.sp1 : max3(r.spike)) + 1.5 + 0.5 * tl;
    float hw = (strip ? psf_hw() + 0.75 : 1.05) + 0.5 * tl;
    pos = v.a.xy + u * (corner.x < 0.0 ? a_lo : a_hi) + vec2(-u.y, u.x) * (corner.y * hw);
    return true;
}

// Cota da extensão na tela (star_bright_cull.comp), com a mesma divisão que o VS faz, e se a estrela
// tem braços (faixa ou linha).
float psf_reach_bound(vec3 energy, float core_half, float trail_len, out bool arms) {
    vec3 e = fx_scale_c2(energy) * psf_beta(max3(energy));
    PsfR r = psf_radii(e);
    arms = psf_has_arms(r);
    return max(psf_reach(r), core_half) + 0.5 * trail_len + 4.0;
}

#endif
