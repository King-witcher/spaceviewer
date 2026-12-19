// PSF do modo OLHO (e a compressão comum) no PASSE BRILHANTE (star_bright.* e near.*): só o
// prefixo brilhante dos chunks e a lista near passam por aqui. A energia se conserva: cada parte é
// normalizada exatamente (soma sobre a grade de pixels). O modo telescópio usa a PSF física de
// psf.glsl.
//
// Divisão da energia RGB FÍSICA E da estrela (a compressão vem depois, em fx_split), com x =
// excesso relativo sobre a saturação, x = max(0, 1 − E0/E_max) (E0 = Tuning::fx_start·S, E_max =
// canal mais forte):
//   agulhas : E·φ_r·x       (coroa ciliar)
//   anel    : E·φ_g·x       (halo lenticular)
//   núcleo  : E·(1 − (φ_r + φ_g)·x)   (o kernel do modo ativo, common.glsl, sem mudança)
// Estrela não saturada (E_max ≤ E0) fica só com o núcleo; a fração cresce só com o excesso, então o
// núcleo continua compacto.
//
// AGULHA: semirreta a partir do centro na direção u, densidade linear por canal
//   ρ_c(r) = 1/((r + r0_c)² N_c)  em [a, ℓ_c],   N_c = 1/(a + r0_c) − 1/(ℓ_c + r0_c)
// r0_c = r0·λ_c/λ_G (o vermelho vai mais longe). ℓ_c: onde o pixel cairia abaixo do corte U.fx1.w,
// ℓ_c ≈ sqrt(E_c (a + r0_c)/corte) − r0_c, limitado a a + U.fx2.w e multiplicado pelo fator de
// comprimento da agulha. Amostragem exata: no eixo maior da direção (p), cada coluna recebe a
// integral exata de ρ no trecho de r que ela cobre; no eixo menor (q), uma caixa de 1 px (cobertura
// por área, soma exatamente 1). Com rastro T (px): a caixa do eixo menor alarga para
// 1 + |T_q − T_p·u_q/u_p| e a janela da coluna para 1 + |T_p| (média), mesma energia.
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
const vec2 FX_CORNERS[6] = vec2[6](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
const float FX_RING_K = 3.5;

// Dados flat de uma parte do passe brilhante.
//   parte 0 (núcleo + difuso): a = (centro xy, rastro xy), b = (energia rgb do difuso, 1 se comprimida), c = (meio-lado do núcleo, 0, 0, 0)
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
// coerente. A CPU (Renderer::fx_ubo) inverte estas mesmas fórmulas para achar o menor E_max com
// algum efeito visível e usa esse valor como limiar do passe brilhante (U.fx0.z): abaixo dele a
// estrela vai pelo caminho normal (pontos), que dá exatamente o mesmo núcleo.
// `emax` = canal mais forte da energia FÍSICA (dá a fração); a visibilidade usa a energia que se
// desenha em cada efeito, fx_c2(emax·f) (= emax·f no modo fiel).
float fx_c2(float em);

vec2 fx_fractions(float emax) {
    if (fx_mode() != 2 || !(emax > U.fx0.y)) {
        return vec2(0.0);
    }
    vec2 f = U.fx1.xy * (1.0 - U.fx0.y / emax);
    float cut = U.fx3.z;
    // Agulha média: pico ≈ E_agulhas/(n·r0) no início (cota superior: ignora o início a > 0).
    if (fx_c2(emax * f.x) / (max(U.fx1.z, 1.0) * U.fx2.x) < cut) {
        f.x = 0.0;
    }
    if (f.y > 0.0) {
        // Anel: pico ≈ E/(2π R σ √(2π)).
        vec3 R, sg, r1, r2, N;
        float c;
        fx_ring_shape(R, sg, r1, r2, c, N);
        float peak = fx_c2(emax * f.y) * (1.0 - c) / N.b;
        if (peak < cut) {
            f.y = 0.0;
        }
    }
    return f;
}

// Compressão (FrameParams::compression; joelho K = U.fx0.w, 3e38 no modo fiel), pelo canal mais
// forte, todos os canais na mesma razão (a cor não muda). Contínuas, C¹, monótonas, ≤ E:
//   núcleo : C1(E) = K·(1 + ln(E/K))
//   efeitos: C2(E) = K·(1 + ln(E/K)/2)², aplicada à energia de CADA efeito (raios, difuso): mais
//            suave que C1 (C2 ≥ C1), e √C2 cresce linearmente com ln E, então o comprimento dos
//            raios (∝ √energia até o corte) cresce com ln E.
float fx_c1(float em) {
    float k = U.fx0.w;
    return em > k ? k * (1.0 + log(em / k)) : em;
}

float fx_c2(float em) {
    float k = U.fx0.w;
    float y = 1.0 + 0.5 * log(em / k);
    return em > k ? k * y * y : em;
}

// Divisão da energia física `e` de uma estrela do passe brilhante em núcleo / raios / difuso, já
// comprimidas. A fração (fx_fractions) vem da energia FÍSICA (o quanto a estrela passa da
// saturação); o núcleo é comprimido por C1 e raios / difuso, cada um, por C2. No modo fiel a soma
// é exata (C1 = C2 = identidade); no comprimido não é física, mas é determinística, monótona em E
// e fica entre C1(E) (C1 subaditiva, C2 ≥ C1) e E.
struct FxSplit {
    vec3 core;
    vec3 rays;
    vec3 glow;
    bool compressed;
};

// e · C(e_max)/e_max (a mesma razão em todos os canais).
vec3 fx_scale_c1(vec3 e) {
    float m = max3(e);
    return m > 0.0 ? e * (fx_c1(m) / m) : e;
}

vec3 fx_scale_c2(vec3 e) {
    float m = max3(e);
    return m > 0.0 ? e * (fx_c2(m) / m) : e;
}

FxSplit fx_split(vec3 e) {
    FxSplit s;
    float em = max3(e);
    vec2 fr = fx_fractions(em);
    s.core = fx_scale_c1(e * (1.0 - fr.x - fr.y));
    s.rays = fx_scale_c2(e * fr.x);
    s.glow = fx_scale_c2(e * fr.y);
    s.compressed = em > U.fx0.w;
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
// Raios
// ---------------------------------------------------------------------------------------------

// Comprimento ℓ_c por canal (px a partir do centro).
vec3 fx_ray_len(vec3 e, float a, float lf, float r0) {
    vec3 r0c = r0 * FX_LAMBDA;
    vec3 l = sqrt(max(e, vec3(0.0)) * (a + r0c) / U.fx1.w) - r0c;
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

// Agulha (olho) com fração `frac` da energia dos raios é visível? Pico ≈ E_agulha/(a + r0) (cota
// inferior do primeiro pixel). A mesma expressão em fx_ray_vertex e em fx_hidden_frac.
bool fx_needle_visible(float e_rays_max, float frac, float a) {
    return e_rays_max * frac >= U.fx3.z * (a + U.fx2.x);
}

// Fração da energia dos raios que cai em agulhas invisíveis (só olho): elas não são desenhadas e a
// energia delas vai para o núcleo (parte 0), então a soma continua exata.
float fx_hidden_frac(float e_rays_max, float a) {
    if (fx_mode() != 2 || !(e_rays_max > 0.0)) {
        return 0.0;
    }
    int half_n = max(fx_rays() / 2, 1);
    float h = 0.0;
    for (int i = 0; i < half_n; i++) {
        float fi = fx_eye_frac(i);
        if (!fx_needle_visible(e_rays_max, fi, a)) {
            h += 2.0 * fi;
        }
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
    // Eixo menor: caixa de largura w (1 px, alargada pela componente do rastro que tira a linha do lugar).
    float w = 1.0 + abs(Tq - s * Tm);
    float cross_w = clamp(0.5 * (w + 1.0) - abs(Q - P * s), 0.0, 1.0) / w;
    if (!(cross_w > 0.0)) {
        return vec3(0.0);
    }
    // Eixo maior: integral exata de ρ no trecho de r coberto pela coluna (alargada por |T_p|).
    float hm = 0.5 * abs(Tm);
    float r1 = (P - 0.5 - hm) / um;
    float r2 = (P + 0.5 + hm) / um;
    float a = v.b.w;
    float r0 = v.c.w;
    vec3 r0c = r0 * FX_LAMBDA;
    vec3 l = fx_ray_len(v.b.rgb, a, v.c.z, r0);
    vec3 lo = clamp(vec3(min(r1, r2)), vec3(a), l);
    vec3 hi = clamp(vec3(max(r1, r2)), vec3(a), l);
    vec3 I = (hi - lo) / ((lo + r0c) * (hi + r0c));
    vec3 N = (l - a) / ((a + r0c) * (l + r0c));
    return v.b.rgb * (I / N) * (cross_w / (1.0 + 2.0 * hm));
}

// Geometria (VS): retângulo orientado que cobre o raio, com folga para o rastro.
vec2 fx_ray_corner(FxV v, vec2 corner) {
    float a = v.b.w;
    vec3 l = fx_ray_len(v.b.rgb, a, v.c.z, v.c.w);
    float lmax = max(l.r, max(l.g, l.b));
    vec2 u = v.c.xy;
    vec2 n = vec2(-u.y, u.x);
    float tl = length(v.a.zw);
    float r = corner.x < 0.0 ? a - 1.5 - 0.5 * tl : lmax + 1.5 + 0.5 * tl;
    // Os pixels com valor ficam a ≤ |u_m|·(w + 1)/2 ≤ 1 + |T|/2 da linha (fx_ray_eval).
    float hw = 1.05 + 0.5 * tl;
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

// Alcance (px) do difuso a partir do centro.
float fx_glow_reach(vec3 e) {
    if (fx_mode() == 2) {
        vec3 R, sg, r1, r2, N;
        float c;
        fx_ring_shape(R, sg, r1, r2, c, N);
        return max(r2.r, max(r2.g, r2.b)) + 1.0;
    }
    return 0.0;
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
// brilhante: núcleo, difuso e raios, e se ela tem raios. Usada só por star_bright_cull.comp para não
// desenhar estrelas cujo efeito todo fica fora da tela (não é classificação: fora da tela nada se
// perde) e para pôr no draw dos raios só as estrelas que têm raios.
float fx_reach_bound(vec3 energy, float core_half, float trail_len, out bool rays) {
    FxSplit sp = fx_split(energy);
    float r = core_half;
    if (max3(sp.glow) > 0.0) {
        r = max(r, fx_glow_reach(sp.glow));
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
// energia a parte 0 já somou ao núcleo via fx_hidden_frac); senão o vértice (px) e os dados flat.
bool fx_ray_vertex(int part, vec2 corner, vec3 e, float frac_rays, vec2 px_open, vec2 px_now, float a, uint seed, out vec2 pos, out FxV v) {
    int n = fx_rays();
    vec2 dir;
    float frac;
    float lf;
    fx_ray_params(seed, part - 1, n, dir, frac, lf);
    v = fx_null();
    pos = vec2(0.0);
    if (fx_mode() == 2 && !fx_needle_visible(max3(e) * frac_rays, frac, a)) {
        return false;
    }
    v.a = vec4(0.5 * (px_open + px_now), px_now - px_open);
    v.b = vec4(e * (frac_rays * frac), a);
    v.c = vec4(dir, lf, U.fx2.x);
    pos = fx_ray_corner(v, corner);
    return true;
}

#endif
