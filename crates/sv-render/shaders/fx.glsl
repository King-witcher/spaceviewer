// PSF do modo OLHO no PASSE BRILHANTE (star_bright.* e near.*): só o prefixo brilhante dos chunks e
// a lista near passam por aqui. A energia se conserva: cada parte é normalizada exatamente (soma
// sobre a grade de pixels). O modo telescópio usa a PSF física de psf.glsl.
//
// Divisão da energia RGB E da estrela pelas frações físicas, com x = excesso relativo sobre o
// limiar, x = max(0, 1 − E0/E_max) (E0 = Tuning::fx_start, branco = 1; E_max = canal mais forte):
//   agulhas : E·φ_r·x       (coroa ciliar)
//   anel    : E·φ_g·x       (halo lenticular)
//   núcleo  : E·(1 − (φ_r + φ_g)·x)   (PSF do olho, psf.glsl, misturada ao núcleo fraco até 4·E0)
// Estrela abaixo de E0 fica só com o núcleo; a fração cresce só com o excesso.
//
// AGULHA (coroa ciliar: difração nas fibras do cristalino; Simpson 1953, van den Berg et al. 2005,
// Ritschel et al. 2009): CUNHA fina a partir do centro na direção u, densidade linear por canal
//   ρ_c(r) = [f_c(r) − f_c(ℓ_c)] / N_c  em [0, ℓ_c],  f_c(r) = 1/(r + r0_c)² − 1/(r + L_c)²
// (N_c = ∫ em [0, ℓ_c], fechada; só [a, ℓ_c] é desenhado, o começo vai ao núcleo): 1/θ² perto
// do centro, 1/θ³ além da escala da coroa L_c
// (FX_CORONA_L raios do anel lenticular: a coroa ciliar fica dentro de poucos graus, Simpson) e
// ZERO na ponta (sem degrau); r0_c, L_c ∝ λ_c (o ângulo de difração cresce com λ: pontas um pouco
// mais vermelhas). A largura cresce com r (cunha de abertura FX_NEEDLE_SPREAD rad), então a agulha
// se abre e some no véu de ofuscamento em vez de seguir como um fio até a borda da tela; estrelas
// mais brilhantes têm agulhas mais longas. ℓ_c: onde o pixel cairia abaixo do corte U.fx1.w
// (fx_ray_len), limitado a a + U.fx2.w, × o fator de comprimento da agulha.
// Amostragem exata: no eixo maior da direção (p), cada coluna recebe a integral exata de ρ no trecho
// de r que ela cobre; no eixo menor (q), uma caixa de largura w ≥ 1 px (cobertura por área, soma
// exatamente 1). Com rastro T (px): a caixa alarga mais |T_q − T_p·u_q/u_p| e a janela da coluna
// para 1 + |T_p| (média), mesma energia.
//
// ANEL: gaussiana radial em torno de R_c = R·λ_c/λ_G (anel vermelho por fora), σ_c = largura·R_c
// (≥ 1.5 px), truncada em ±3.5σ (menos o valor na borda), normalizada analiticamente; com rastro,
// média de K cópias deslocadas ao longo do rastro.
//
// As agulhas vêm em PARES opostos (a difração de Fraunhofer é centro-simétrica), com ângulo, peso e
// comprimento por um hash fixo da estrela; ficam presas à tela (como no olho), não ao céu.
#ifndef SV_FX_GLSL
#define SV_FX_GLSL

#include "common.glsl"

// λ dominante dos primários sRGB / λ do verde (os mesmos de GM_EXT_K_*).
const vec3 FX_LAMBDA = vec3(611.4, 549.1, 464.3) / 549.1;
// Cantos dos dois triângulos de uma parte (TRIANGLE_LIST, 6 vértices por parte).
// Global não-const (indexado por gl_VertexIndex): vira array em `constant` no Metal (ver GM_*_T).
vec2 FX_CORNERS[6] = vec2[6](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
const float FX_RING_K = 3.5;
// Agulhas: abertura (rad) da cunha e escala da coroa (raios do anel lenticular).
const float FX_NEEDLE_SPREAD = 0.02;
const float FX_CORONA_L = 1.5;

// Dados flat de uma parte do passe brilhante.
//   parte 0 (núcleo + difuso): a = (centro xy, rastro xy), b = (energia rgb do difuso, 0), c = (alcance e fração no splat da PSF do olho, eye_setup; 0, 0)
//   raio:                      a = (centro xy, rastro xy), b = (energia rgb do raio, início a), c = (direção xy, fator de comprimento, r0)
struct FxV {
    vec4 a;
    vec4 b;
    vec4 c;
};

FxV fx_null() {
    return FxV(vec4(0.0), vec4(0.0), vec4(1.0, 0.0, 1.0, 1.0));
}

int fx_mode() {
    return int(U.fx0.x + 0.5);
}

// Marca na entrada (estrela, draw) da lista do passe brilhante: a estrela tem raios/braços (estão no
// draw dos raios, star_bright_cull.comp).
const uint BRIGHT_ARMS = 0x80000000u;

int fx_rays() {
    return int(U.fx1.z + 0.5);
}

void fx_ring_shape(out vec3 R, out vec3 sg, out vec3 r1, out vec3 r2, out float c, out vec3 N);

// Frações (raios, difuso) da energia da estrela, pelo excesso sobre E0. Uma parte cujo pixel mais
// claro (canal mais forte) ficaria abaixo do limiar de visibilidade U.fx3.z não é desenhada: a
// energia dela fica no núcleo. A mesma função em todas as partes da estrela (VS), então a divisão é
// coerente. `emax` = canal mais forte da energia da estrela.
vec2 fx_fractions(float emax) {
    if (!(emax > U.fx0.y)) {
        return vec2(0.0);
    }
    vec2 f = U.fx1.xy * (1.0 - U.fx0.y / emax);
    float cut = U.fx3.z;
    // Agulha média: pico ≈ E_agulhas/(n·r0) no início (cota superior: ignora o início a > 0).
    if (emax * f.x / (max(U.fx1.z, 1.0) * U.fx2.x) < cut) {
        f.x = 0.0;
    }
    if (f.y > 0.0) {
        // Anel: pico ≈ E/(2π R σ √(2π)).
        vec3 R, sg, r1, r2, N;
        float c;
        fx_ring_shape(R, sg, r1, r2, c, N);
        float peak = emax * f.y * (1.0 - c) / N.b;
        if (peak < cut) {
            f.y = 0.0;
        }
    }
    return f;
}

// Divisão da energia `e` de uma estrela do passe brilhante (olho) em núcleo / raios / difuso pelas
// frações físicas (fx_fractions); a soma é exata.
struct FxSplit {
    vec3 core;
    vec3 rays;
    vec3 glow;
};

FxSplit fx_split(vec3 e) {
    FxSplit s;
    vec2 fr = fx_fractions(max3(e));
    s.core = e * (1.0 - fr.x - fr.y);
    s.rays = e * fr.x;
    s.glow = e * fr.y;
    return s;
}

float fx_erf(float x) {
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return x < 0.0 ? -y : y;
}

vec3 fx_erf(vec3 x) {
    return vec3(fx_erf(x.r), fx_erf(x.g), fx_erf(x.b));
}

// ---------------------------------------------------------------------------------------------
// PSF do olho (src/eye.rs): ofuscamento da CIE em pixels. Parte interna (ρ ≲ 2.5 px) num splat
// compacto (gaussiana σ_g ⊗ tenda, psf.glsl), externa p(ρ)·W(ρ) por pixel até o alcance.
// U.eye[0] = (F_in, σ_g, ln ρ0, 1/ln γ); U.eye[1] = (borda dos discos, k_min, C_out total, 0);
// U.eye_tab[k] = (ln p(ρ_k) por px², C_out(ρ_k) = ∫₀^ρk p·W dA), ρ_k = ρ0·γ^k.
// ---------------------------------------------------------------------------------------------
const int EYE_TAB = 64;

float eye_rho_k(int k) {
    return exp(U.eye[0].z + float(k) / U.eye[0].w);
}

float eye_kf(float rho) {
    return (log(max(rho, 1e-6)) - U.eye[0].z) * U.eye[0].w;
}

// Densidade (fração por px²) da PSF do olho a ρ px (interpolação log-log).
float eye_p(float rho) {
    float kf = clamp(eye_kf(rho), 0.0, float(EYE_TAB - 1));
    int k0 = min(int(kf), EYE_TAB - 2);
    return exp(mix(U.eye_tab[k0].x, U.eye_tab[k0 + 1].x, kf - float(k0)));
}

float eye_w(float rho) {
    return smoothstep(0.5, 2.5, rho);
}

// Energia da parte externa até ρ.
float eye_cout(float rho) {
    float kf = eye_kf(rho);
    if (kf <= 0.0) {
        return 0.0;
    }
    kf = min(kf, float(EYE_TAB - 1));
    int k0 = min(int(kf), EYE_TAB - 2);
    return mix(U.eye_tab[k0].y, U.eye_tab[k0 + 1].y, kf - float(k0));
}

// Alcance (px) da parte externa para a energia em (canal mais forte): o primeiro ρ_k ≥ 2.5 px com
// em·p(ρ_k) abaixo do corte, limitado ao alcance máximo.
float eye_reach(float em) {
    if (!(em > 0.0)) {
        return 0.0;
    }
    float lc = log(U.fx1.w / em);
    int lo = int(U.eye[1].y);
    int hi = EYE_TAB - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (U.eye_tab[mid].x < lc) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return min(eye_rho_k(lo), U.fx2.w);
}

// ---------------------------------------------------------------------------------------------
// Raios
// ---------------------------------------------------------------------------------------------

// Escala da coroa (px, por canal, ∝ λ): FX_CORONA_L raios do anel lenticular.
vec3 fx_corona_l() {
    return FX_CORONA_L * U.fx2.y * FX_LAMBDA;
}

// Comprimento ℓ_c por canal (px a partir do centro): onde o pixel cairia abaixo do corte. Com
// X = E_c r0_c/corte, o pixel vale ~X·corte/r² perto, /(abertura·r³) quando a cunha alarga e
// ·2L/(abertura·r⁴) além da escala da coroa L: ℓ ≈ min(√X, ∛(X/abertura), ∜(2L·X/abertura)) − r0_c,
// limitado ao alcance máximo, × o fator de comprimento lf.
vec3 fx_ray_len(vec3 e, float a, float lf, float r0) {
    vec3 r0c = r0 * FX_LAMBDA;
    vec3 x = max(e, vec3(0.0)) * r0c / U.fx1.w;
    vec3 l = min(min(sqrt(x), pow(x / FX_NEEDLE_SPREAD, vec3(1.0 / 3.0))), pow(2.0 * fx_corona_l() * x / FX_NEEDLE_SPREAD, vec3(0.25))) - r0c;
    l = min(l, vec3(a + U.fx2.w));
    return max(a + (l - a) * lf, vec3(a + 1.0));
}

// Olho: fração da energia dos raios em CADA agulha do par i da tabela fixa
// W(i) = 0.15 + 1.85·u(i)³ (poucas agulhas fortes); Σ W = U.fx3.y (a CPU soma com o mesmo hash).
float fx_eye_frac(int i) {
    float u = float(sky_hash(uint(i) * 0x9E3779B9u + 0x51ED270Bu) >> 8) * (1.0 / 16777216.0);
    return (0.15 + 1.85 * u * u * u) / (2.0 * U.fx3.y);
}

// Parâmetros do raio k (de n) da estrela com semente `seed`: direção, fração da energia dos raios,
// fator de comprimento (agulhas do olho, em pares opostos).
void fx_ray_params(uint seed, int k, int n, out vec2 dir, out float frac, out float lf) {
    int half_n = max(n / 2, 1);
    int j = k % half_n;
    float sgn = k < half_n ? 1.0 : -1.0;
    uint hs = sky_hash(seed);
    float rot = float(hs >> 8) * (1.0 / 16777216.0);
    // Peso do par j: tabela fixa (fx_eye_frac) deslocada ciclicamente por estrela,
    // i = (j + desloc.) mod n/2. Ângulo e comprimento: hash da estrela e de j.
    int i = int((uint(j) + (hs >> 3)) % uint(half_n));
    uint h = sky_hash(seed ^ (uint(j) * 0x9E3779B9u + 0x7F4A7C15u));
    float h1 = float(h >> 8) * (1.0 / 16777216.0);
    float h3 = float(sky_hash(h ^ 0x2545F491u) >> 8) * (1.0 / 16777216.0);
    float ang = PI * ((float(j) + 0.5 + 0.8 * (h1 - 0.5)) / float(half_n) + 2.0 * rot);
    dir = sgn * vec2(cos(ang), sin(ang));
    frac = fx_eye_frac(i);
    lf = 0.35 + 0.65 * h3;
}

// Início dos raios (px a partir do centro): fração do meio-lado do núcleo, ou a borda do disco.
float fx_ray_start(float core_half, float a_min) {
    return max(U.fx3.x * core_half, a_min);
}

// Agulha (olho) com fração `frac` da energia dos raios é visível? Valor no começo dela (r = a)
// ≈ E_agulha·r0/(a + r0)² (perfil normalizado a partir do centro). A mesma expressão em
// fx_ray_vertex e em fx_hidden.
bool fx_needle_visible(float e_rays_max, float frac, float a) {
    float r0 = U.fx2.x;
    return e_rays_max * frac * r0 >= U.fx3.z * (a + r0) * (a + r0);
}

// ∫ de x a ℓ de f_c(r) − f_c(ℓ) (perfil da agulha sem normalização), forma estável.
vec3 fx_needle_int(vec3 x, vec3 l, vec3 r0c, vec3 L) {
    vec3 fl = 1.0 / ((l + r0c) * (l + r0c)) - 1.0 / ((l + L) * (l + L));
    return (l - x) * (1.0 / ((x + r0c) * (l + r0c)) - 1.0 / ((x + L) * (l + L)) - fl);
}

// Fração (por canal) da energia dos raios que NÃO é desenhada e vai para o núcleo (parte 0), para a
// soma continuar exata: as agulhas invisíveis inteiras e, nas visíveis, o trecho r < a (a agulha
// nasce no centro; o começo fica dentro do núcleo ou do disco resolvido). Os mesmos parâmetros por
// agulha de fx_ray_vertex (fx_ray_params com a mesma semente; as duas agulhas de um par são iguais).
vec3 fx_hidden(vec3 e_rays, float a, uint seed) {
    if (!(max3(e_rays) > 0.0)) {
        return vec3(0.0);
    }
    int n = fx_rays();
    int half_n = max(n / 2, 1);
    vec3 r0c = U.fx2.x * FX_LAMBDA;
    vec3 L = fx_corona_l();
    vec3 h = vec3(0.0);
    for (int j = 0; j < half_n; j++) {
        vec2 dir;
        float frac;
        float lf;
        fx_ray_params(seed, j, n, dir, frac, lf);
        if (!fx_needle_visible(max3(e_rays), frac, a)) {
            h += 2.0 * frac;
            continue;
        }
        vec3 l = fx_ray_len(e_rays * frac, a, lf, U.fx2.x);
        h += 2.0 * frac * (1.0 - fx_needle_int(vec3(a), l, r0c, L) / fx_needle_int(vec3(0.0), l, r0c, L));
    }
    return h;
}

// Valor RGB de um raio no fragmento.
vec3 fx_ray_eval(vec2 frag, FxV v) {
    vec2 d = frag - v.a.xy;
    vec2 T = v.a.zw;
    vec2 u = v.c.xy;
    bool sw = abs(u.y) > abs(u.x);
    float um = sw ? u.y : u.x;
    float uq = sw ? u.x : u.y;
    float P = sw ? d.y : d.x;
    float Q = sw ? d.x : d.y;
    float Tm = sw ? T.y : T.x;
    float Tq = sw ? T.x : T.y;
    float s = uq / um;
    // Trecho de r coberto pela coluna (alargada por |T_p|).
    float hm = 0.5 * abs(Tm);
    float r1 = (P - 0.5 - hm) / um;
    float r2 = (P + 0.5 + hm) / um;
    float a = v.b.w;
    float r0 = v.c.w;
    vec3 r0c = r0 * FX_LAMBDA;
    vec3 l = fx_ray_len(v.b.rgb, a, v.c.z, r0);
    // Eixo menor: caixa de largura w = 1 px + a componente do rastro que tira a linha do lugar + a
    // abertura da cunha (FX_NEEDLE_SPREAD·r, em unidades da coluna).
    float rm = clamp(0.5 * (r1 + r2), a, max3(l));
    float w = 1.0 + abs(Tq - s * Tm) + FX_NEEDLE_SPREAD * rm / abs(um);
    float cross_w = clamp(0.5 * (w + 1.0) - abs(Q - P * s), 0.0, 1.0) / w;
    if (!(cross_w > 0.0)) {
        return vec3(0.0);
    }
    // Eixo maior: integral exata de ρ_c no trecho.
    vec3 lo = clamp(vec3(min(r1, r2)), vec3(a), l);
    vec3 hi = clamp(vec3(max(r1, r2)), vec3(a), l);
    vec3 L = fx_corona_l();
    vec3 fl = 1.0 / ((l + r0c) * (l + r0c)) - 1.0 / ((l + L) * (l + L));
    vec3 I = (hi - lo) * (1.0 / ((lo + r0c) * (hi + r0c)) - 1.0 / ((lo + L) * (hi + L)) - fl);
    vec3 N = fx_needle_int(vec3(0.0), l, r0c, L);
    return v.b.rgb * (I / N) * (cross_w / (1.0 + 2.0 * hm));
}

// Geometria (VS): retângulo orientado que cobre o raio, com folga para o rastro e a cunha.
vec2 fx_ray_corner(FxV v, vec2 corner) {
    float a = v.b.w;
    vec3 l = fx_ray_len(v.b.rgb, a, v.c.z, v.c.w);
    float lmax = max3(l);
    vec2 u = v.c.xy;
    vec2 n = vec2(-u.y, u.x);
    float tl = length(v.a.zw);
    float r = corner.x < 0.0 ? a - 1.5 - 0.5 * tl : lmax + 1.5 + 0.5 * tl;
    // Os pixels com valor ficam a ≤ |u_m|·(w + 1)/2 da linha (fx_ray_eval).
    float hw = 1.05 + 0.5 * tl + 0.5 * FX_NEEDLE_SPREAD * (lmax + 1.5);
    return v.a.xy + u * r + n * (corner.y * hw);
}

// ---------------------------------------------------------------------------------------------
// Anel lenticular (olho)
// ---------------------------------------------------------------------------------------------

void fx_ring_shape(out vec3 R, out vec3 sg, out vec3 r1, out vec3 r2, out float c, out vec3 N) {
    R = min(U.fx2.y * FX_LAMBDA, vec3(U.fx2.w));
    sg = max(U.fx2.z * R, vec3(1.5));
    c = exp(-0.5 * FX_RING_K * FX_RING_K);
    r1 = max(R - FX_RING_K * sg, vec3(0.0));
    r2 = R + FX_RING_K * sg;
    vec3 i2s = 1.0 / (2.0 * sg * sg);
    vec3 g1 = exp(-(r1 - R) * (r1 - R) * i2s);
    vec3 g2 = exp(-(r2 - R) * (r2 - R) * i2s);
    vec3 erfd = fx_erf((r2 - R) / (sg * 1.41421356)) - fx_erf((r1 - R) / (sg * 1.41421356));
    N = 2.0 * PI * (sg * sg * (g1 - g2) + R * sg * 1.25331414 * erfd) - c * PI * (r2 * r2 - r1 * r1);
}

// Alcance (px) do difuso (anel) a partir do centro.
float fx_glow_reach() {
    vec3 R, sg, r1, r2, N;
    float c;
    fx_ring_shape(R, sg, r1, r2, c, N);
    return max(r2.r, max(r2.g, r2.b)) + 1.0;
}

vec3 fx_glow_eval(vec2 frag, FxV v) {
    vec3 e = v.b.rgb;
    if (!(max3(e) > 0.0)) {
        return vec3(0.0);
    }
    vec2 T = v.a.zw;
    float L = length(T);
    vec3 acc = vec3(0.0);
    vec3 R, sg, r1, r2, N;
    float c;
    fx_ring_shape(R, sg, r1, r2, c, N);
    int K = clamp(int(L / max(0.5 * sg.b, 0.5)) + 1, 1, 16);
    vec3 i2s = 1.0 / (2.0 * sg * sg);
    for (int j = 0; j < K; j++) {
        vec2 d = frag - (v.a.xy + T * ((float(j) + 0.5) / float(K) - 0.5));
        float rho = length(d);
        acc += max(exp(-(rho - R) * (rho - R) * i2s) - c, vec3(0.0));
    }
    return e * acc / (N * float(K));
}

// ---------------------------------------------------------------------------------------------
// Montagem no vertex shader
// ---------------------------------------------------------------------------------------------

// Cota superior (px, a partir do centro do rastro) de tudo o que a estrela desenha no passe
// brilhante do olho: núcleo (PSF do olho), anel e agulhas, e se ela tem agulhas. Usada só por
// star_bright_cull.comp para não desenhar estrelas cujo efeito todo fica fora da tela (não é
// classificação: fora da tela nada se perde) e para pôr no draw dos raios só as estrelas que têm raios.
float fx_reach_bound(vec3 energy, float core_half, float trail_len, out bool rays) {
    FxSplit sp = fx_split(energy);
    // PSF do olho (cota: toda a energia do núcleo e dos raios).
    float r = max(core_half, eye_reach(max3(sp.core + sp.rays)));
    if (max3(sp.glow) > 0.0) {
        r = max(r, fx_glow_reach());
    }
    rays = max3(sp.rays) > 0.0;
    if (rays) {
        vec3 l = fx_ray_len(sp.rays, max(U.fx3.x, 1.0) * core_half + 1.0, 1.0, U.fx2.x);
        r = max(r, max(l.r, max(l.g, l.b)));
    }
    return r + 0.5 * trail_len + 4.0;
}

// Semente fixa por estrela (hash dos bits da posição / luminosidade).
uint fx_seed(vec3 p) {
    return sky_hash(floatBitsToUint(p.x) ^ sky_hash(floatBitsToUint(p.y) ^ sky_hash(floatBitsToUint(p.z))));
}

// Parte `part` (≥ 1: raio part − 1) de uma estrela com energia e (rgb), rastro px_open → px_now e
// início `a` (fx_ray_start). Devolve false se o raio não se desenha (agulha invisível do olho, cuja
// energia a parte 0 já somou ao núcleo via fx_hidden); senão o vértice (px) e os dados flat.
bool fx_ray_vertex(int part, vec2 corner, vec3 e, float frac_rays, vec2 px_open, vec2 px_now, float a, uint seed, out vec2 pos, out FxV v) {
    int n = fx_rays();
    vec2 dir;
    float frac;
    float lf;
    fx_ray_params(seed, part - 1, n, dir, frac, lf);
    v = fx_null();
    pos = vec2(0.0);
    if (!fx_needle_visible(max3(e) * frac_rays, frac, a)) {
        return false;
    }
    v.a = vec4(0.5 * (px_open + px_now), px_now - px_open);
    v.b = vec4(e * (frac_rays * frac), a);
    v.c = vec4(dir, lf, U.fx2.x);
    pos = fx_ray_corner(v, corner);
    return true;
}

#endif
