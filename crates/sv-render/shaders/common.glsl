// Código compartilhado por TODOS os shaders de estrelas (chunks: pontos, pontos-com-rastro e
// quads; lista near). Decodificação de GpuStar, energia, kernel (PSF), classificação ponto/quad e
// avaliação do kernel no fragment shader. Ver docs/DESIGN.md, "Renderização de estrelas".
//
// O kernel é escolhido em tempo de compilação: cada shader de estrelas é compilado duas vezes
// (build.rs), sem define = COMPACT e com -DSV_GAUSSIAN = GAUSSIAN. Os dois modos expõem a MESMA
// interface (é o que os .vert/.frag usam):
//
//   struct StaticV / TrailV            dados "flat" do vertex para o fragment shader
//   float static_half_side(energy)     meio-lado do quadrado que cobre a estrela sem rastro
//   void  static_kernel(energy, center, out StaticV)
//   void  trail_kernel(energy, px_open, px_now, out TrailGeo, out TrailV)
//   vec3  static_eval(frag, StaticV)   valor RGB do pixel (já em unidades de energia)
//   vec3  trail_eval(frag, TrailV)
//
// Regra de desempenho: StaticV/TrailV carregam só o mínimo para o caso comum (estrela não
// saturada); o que depende de saturação é recalculado no fragment shader a partir da energia
// (estrelas saturadas são uma fração ínfima). Cada float a mais de varying custa caro com
// dezenas de milhões de estrelas.
//
// `energy` é a energia RGB total da estrela neste quadro (já com a extinção): para acrescentar
// outro termo de energia por estrela (picos de difração) basta somar/derivar dele ANTES de
// chamar o kernel (em `star_energy`), ou chamar um kernel próprio com a mesma `energy` — nada
// aqui depende de como ela foi obtida.
#ifndef SV_COMMON_GLSL
#define SV_COMMON_GLSL

// Só as constantes de extinção por canal (GM_EXT_K_*) são usadas aqui; o resto é eliminado.
#include "galaxy_model.glsl"
#include "sky.glsl"

const float PI = 3.14159265358979323846;
const float INV_PI = 0.31830988618379067;
const float INV_E = 0.36787944117144233;

layout(set = 0, binding = 0, std140) uniform FrameUbo {
    mat3 view_now;   // mundo -> câmera no fechamento do obturador
    mat3 view_open;  // idem na abertura (= view_now sem motion blur)
    mat3 view_mid;   // média das duas (draws sem rastro são desenhados no meio do obturador)
    vec4 proj;       // x = distância focal em px, y = W/2, z = H/2, w = folga do gl_PointSize
    vec4 inv_half;   // x = 2/W, y = 2/H, z = lado máximo de ponto (px), w = piso do raio do flanco gaussiano com rastro (px)
    vec4 photo;      // x = log2(exposure/(4π)) − 32, y = e_cut_v, z = A0 = 2π·σ², w = S (saturação)
    vec4 kern;       // x = cut, y = bilinear_lo, z = 1/(bilinear_hi − bilinear_lo), w = exposure/(4π)
    vec4 near;       // xyz = near_offset_open, w = coeficiente de escurecimento de borda
    vec4 comp;       // modo compacto: x = lado em que começa a virar disco, y = lado em que é só disco, z = 1/S
    vec4 sky0;       // xyz = câmera (fechamento) − câmera do campo de extinção (pc), w = poeira (0/1)
    vec4 sky1;       // P0 do campo (sky.glsl)
    vec4 sky2;       // P1 do campo (sky.glsl)
    // PSF do instrumento e compressão (fx.glsl; energias por canal, 3e38 = desligado):
    vec4 fx0;        // x = modo (0 compacto, 1 telescópio, 2 olho), y = E0 (início dos efeitos), z = limiar do passe brilhante, w = joelho da compressão
    vec4 fx1;        // x = fração máx. nos raios, y = fração máx. no brilho difuso (halo/anel), z = nº de raios, w = corte de truncamento (energia/px)
    vec4 fx2;        // x = r0 dos raios (px, em 549 nm), y = escala do brilho difuso (px: raio do halo / raio do anel), z = largura relativa do anel, w = alcance máximo (px)
    vec4 fx3;        // x = início dos raios (fração do meio-lado do núcleo), y = Σ pesos das agulhas (olho), zw = livres
    vec4 psf[6];     // PSF física do telescópio (psf.glsl / src/psf.rs)
    vec4 psf_tab[256]; // 4 tabelas radiais de 64 (src/psf.rs)
    vec4 lut[256];   // cor por temperatura (sRGB linear, Y = 1)
} U;

// Campo de extinção A_V(direção, profundidade) centrado na câmera (sky.glsl, src/sky.rs).
layout(set = 1, binding = 0) uniform sampler3D u_ext_field;

// ---------------------------------------------------------------------------------------------
// Decodificação e projeção (vertex shaders)
// ---------------------------------------------------------------------------------------------

vec3 lut_color(float t) { // t em [0, 255]
    float fi = min(floor(t), 254.0);
    int i = int(fi);
    return mix(U.lut[i].rgb, U.lut[i + 1].rgb, t - fi);
}

vec3 star_color(uint packed) {
    return lut_color(float(packed >> 16) * (255.0 / 65535.0));
}

// lum_v · exposure / (4π): falta só dividir por d².
float star_lum_exposed(uint packed) {
    return exp2(float(packed & 0xFFFFu) * (1.0 / 1024.0) + U.photo.x);
}

// Câmera: +X direita, +Y cima, −Z frente. Devolve posição em pixels (origem no canto superior
// esquerdo, y para baixo, como gl_FragCoord).
vec2 project_px(vec3 pc) {
    precise float s = U.proj.x / (-pc.z);
    precise vec2 px = vec2(U.proj.y + pc.x * s, U.proj.z - pc.y * s);
    return px;
}

vec4 px_to_clip(vec2 px) {
    return vec4(px * U.inv_half.xy - 1.0, 0.5, 1.0);
}

const vec4 CULL_POS = vec4(-2.0, -2.0, 0.5, 1.0);

// Folga dos quads (px): os vértices são arredondados para a grade sub-pixel do rasterizador.
const float QUAD_PAD = 1.0 / 64.0;

float max3(vec3 v) {
    return max(v.r, max(v.g, v.b));
}

// Classificação ponto/quad — a MESMA função em todos os vertex shaders de chunks.
bool is_big(float half_side) {
    return 2.0 * half_side > U.inv_half.z;
}

// Estrela do prefixo brilhante que vai para o PASSE BRILHANTE (star_bright.*): não cabe num ponto,
// ou o instrumento lhe dá raios/brilho difuso (maior canal > E0), ou foi comprimida (> joelho).
// U.fx0.z = min dos dois limiares ativos. A MESMA função em todos os vertex shaders de chunks
// (pontos e quads recusam, o passe brilhante aceita).
bool needs_bright(vec3 energy, float half_side) {
    return is_big(half_side) || max3(energy) > U.fx0.z;
}

// Retângulo orientado (quads) e quadrado alinhado aos eixos (pontos) que cobrem uma estrela com rastro.
struct TrailGeo {
    vec2 center;     // px
    vec2 dir;        // direção do rastro (unitária)
    vec2 ext;        // meia-extensão ao longo de dir / perpendicular
    float half_side; // meio-lado do quadrado alinhado aos eixos
};

// ---------------------------------------------------------------------------------------------
// Peças de amostragem POR ÁREA (soma exata sobre a grade de pixels), usadas pelos dois modos.
// ---------------------------------------------------------------------------------------------

// Uma caixa 1-D de largura s ≥ 1 amostrada por área (cobertura = clamp((s+1)/2 − |d|, 0, 1)) soma
// exatamente s para qualquer posição, mas o centróide da imagem amostrada só coincide com o
// centro da caixa quando s é inteiro (erro de até 0.086 px). Esta função devolve ONDE pôr o
// centro da caixa para que o centróide amostrado seja exatamente y0 (inversa fechada do mapa
// centro -> centróide, que é linear por partes e crescente). Com s inteiro devolve y0.
// Coordenadas como gl_FragCoord: o pixel k cobre [k, k+1] e tem centro em k + 0.5.
vec3 box_center(vec3 y0, vec3 s) {
    vec3 n = floor(s);
    vec3 f = s - n;
    vec3 T0 = n * (0.5 * (n - 1.0) + f);
    vec3 y = y0 - 0.5;                 // em unidades de "centro de pixel = inteiro"
    vec3 kL = floor(y - T0 / s);       // pixel que contém a borda esquerda da caixa
    vec3 T = s * (y - kL);
    vec3 T1 = T0 + n * (1.0 - f);
    // a = posição da borda esquerda dentro do pixel kL (0 … 1)
    vec3 a = mix((T - T0) / n, (1.0 - f) + (T - T1) / (n + 1.0), step(T1, T));
    return kL + a + 0.5 * s;
}

float box_center(float y0, float s) {
    return box_center(vec3(y0), vec3(s)).x;
}

// Cobertura exata de um pixel por um meio-plano: dist = distância com sinal do centro do pixel à
// borda (> 0 dentro), n = normal unitária da borda. É a integral do trapézio que o pixel projeta
// na direção da normal (rampa de largura |nx| + |ny|).
vec3 edge_coverage(vec3 dist, vec2 n) {
    vec2 an = abs(n);
    float a = max(an.x, an.y);
    float b = max(min(an.x, an.y), 0.01);
    vec3 x = clamp(dist + 0.5 * (a + b), 0.0, a + b);
    vec3 g1 = max(x - b, 0.0);
    vec3 g2 = max(x - a, 0.0);
    return clamp((x * x - g1 * g1 - g2 * g2) * (0.5 / (a * b)), 0.0, 1.0);
}

// Faixa de largura 1 px ao longo de um segmento, amostrada por área; soma exatamente Lm + 1 e o
// centróide é exatamente o meio do segmento, para qualquer ângulo, comprimento e posição.
// Coordenadas (p, q) = (eixo maior, eixo menor) do segmento. geo = (centro p, centro q, inclinação
// dq/dp, Lm/2); pcc = box_center(centro p, Lm + 1). Com Lm = 0 é o splat bilinear 2×2.
//   coluna p: cobertura da caixa [−(Lm+1)/2, (Lm+1)/2] em p  ×  cobertura de uma caixa de 1 px em q
//   centrada na MÉDIA da linha q(p) sobre o trecho da caixa que cai na coluna.
float band_unit(vec2 p, float pcc, vec4 geo) {
    float hL = geo.w;
    float dp = p.x - pcc;
    float ovp = clamp(hL + 1.0 - abs(dp), 0.0, 1.0);
    float a = max(dp - 0.5, -hL - 0.5);
    float b = min(dp + 0.5, hL + 0.5);
    float ya = min(abs(a), hL);
    float yb = min(abs(b), hL);
    float ql = geo.y + geo.z * (yb * (abs(b) - 0.5 * yb) - ya * (abs(a) - 0.5 * ya)) / max(b - a, 1e-6);
    return ovp * clamp(1.0 - abs(p.y - ql), 0.0, 1.0);
}

#ifndef SV_GAUSSIAN
// =============================================================================================
// Modo COMPACT ("enchimento compacto"): por canal, a energia E_c ocupa o mínimo de pixels sem
// passar de S.
//   sem rastro:  lado s = max(1, sqrt(E_c/S)), densidade E_c/s² (≤ S);
//                quadrado amostrado por área (s = 1 é o bilinear 2×2), com o centro corrigido por
//                box_center para o centróide ser exato; para s grande vira disco de mesma área
//                (R² = s²/π − 1/12, borda = cobertura exata de meio-plano); mistura por
//                t = smoothstep(comp.x, comp.y, s).
//   com rastro (Lm = projeção do segmento no eixo maior, L = comprimento):
//                largura w = max(1, (−Lm + sqrt(Lm² + 4E_c/S))/2), área w(Lm + w), densidade
//                E_c/área; faixa de largura w ao longo do segmento (como band_unit) e, para w
//                grande, cápsula de mesma área (πR² + 2RL + π/12 = área); mesma mistura em w.
//
// Desempenho: o vertex shader passa só o mínimo (5 floats sem rastro, 8 com rastro). O caso
// comum (nenhum canal saturado: s = 1 / w = 1) é o bilinear / a faixa de 1 px direto no fragment
// shader; o caso saturado (raro) recalcula s, w, R, t e as correções de centróide por fragmento.
// A geometria (tamanho do ponto/quad) sai só do canal mais forte, em escalar.
// =============================================================================================

struct StaticV {
    vec4 a;  // centro xy, energia r, g
    float b; // energia b
};

struct TrailV {
    vec4 geo; // centro p, centro q, inclinação dq/dp, ±(Lm/2 + 1): negativo = p é o eixo y
    vec4 ed;  // rgb = E_c/(Lm + 1) (densidade da faixa de 1 px), a = centro p corrigido dessa faixa
};

StaticV static_null() {
    return StaticV(vec4(0.0), 0.0);
}

TrailV trail_null() {
    return TrailV(vec4(0.0, 0.0, 0.0, 1.0), vec4(0.0));
}

float static_half_side(vec3 energy) {
    precise float x = max3(energy) * U.comp.z;
    if (!(x > 1.0)) {
        return 1.0; // s = 1: splat bilinear 2×2
    }
    precise float s = sqrt(x);
    precise float t = smoothstep(U.comp.x, U.comp.y, s);
    // +0.125: a correção de centróide desloca o quadrado em até 0.086 px (só quando s > 1).
    precise float sq = t < 1.0 ? 0.5 * (s + 1.0) + 0.125 : 0.0;
    precise float rd = t > 0.0 ? sqrt(max(s * s * INV_PI - 1.0 / 12.0, 0.0)) + 0.7072 : 0.0;
    return max(sq, rd);
}

void static_kernel(vec3 energy, vec2 center, out StaticV v) {
    v.a = vec4(center, energy.rg);
    v.b = energy.b;
}

void trail_kernel(vec3 energy, vec2 px_open, vec2 px_now, out TrailGeo g, out TrailV v) {
    precise vec2 delta = px_now - px_open;
    precise vec2 center = 0.5 * (px_now + px_open);
    precise float L = length(delta);
    precise vec2 ad = abs(delta);
    precise float Lm = max(ad.x, ad.y);
    bool swap = ad.y > ad.x;
    precise vec2 dir = vec2(1.0, 0.0);
    precise float m = 0.0;
    if (L > 1e-4) {
        dir = delta / L;
        m = swap ? delta.x / delta.y : delta.y / delta.x;
    } else {
        L = 0.0;
        Lm = 0.0;
    }
    float pc = swap ? center.y : center.x;
    float qc = swap ? center.x : center.y;
    v.geo = vec4(pc, qc, m, swap ? -(0.5 * Lm + 1.0) : 0.5 * Lm + 1.0);
    v.ed = vec4(energy / (Lm + 1.0), box_center(pc, Lm + 1.0));
    // Geometria: o canal de maior energia tem o maior w, t e R.
    precise float emax = max3(energy);
    precise float w = max(0.5 * (sqrt(Lm * Lm + 4.0 * emax * U.comp.z) - Lm), 1.0);
    precise float t = smoothstep(U.comp.x, U.comp.y, w);
    precise float R = t > 0.0 ? (sqrt(max(L * L + PI * w * (w + Lm) - PI * PI / 12.0, 0.0)) - L) * INV_PI : 0.0;
    precise float q1 = abs(dir.x) + abs(dir.y);
    // +0.125: folga das correções de centróide (não há correção com w = 1 e Lm = 0).
    precise float sq = t < 1.0 ? 0.5 * (w + 1.0) + (w > 1.0 || Lm > 0.0 ? 0.125 : 0.0) : 0.0;
    precise float rd = t > 0.0 ? R + 0.7072 : 0.0;
    g.center = center;
    g.dir = dir;
    g.ext = vec2(0.5 * L + max(sq * q1, rd), max(sq * q1, rd));
    g.half_side = 0.5 * Lm + max(sq, rd);
}

// Caso saturado sem rastro (algum canal com s > 1), por fragmento.
vec3 static_eval_sat(vec2 frag, vec2 c, vec3 e) {
    vec3 s2 = max(e * U.comp.z, 1.0);
    vec3 s = sqrt(s2);
    vec3 hs = 0.5 * (s + 1.0);
    vec3 cx = box_center(vec3(c.x), s);
    vec3 cy = box_center(vec3(c.y), s);
    vec3 cov = clamp(hs - abs(frag.x - cx), 0.0, 1.0) * clamp(hs - abs(frag.y - cy), 0.0, 1.0);
    vec3 t = smoothstep(vec3(U.comp.x), vec3(U.comp.y), s);
    if (t.r + t.g + t.b > 0.0) {
        vec3 R = sqrt(max(s2 * INV_PI - 1.0 / 12.0, 0.0));
        vec2 d = frag - c;
        float rho = length(d);
        vec2 n = rho > 1e-6 ? d / rho : vec2(1.0, 0.0);
        cov = mix(cov, edge_coverage(R - rho, n), t);
    }
    return e / s2 * cov;
}

vec3 static_eval(vec2 frag, StaticV v) {
    vec3 e = vec3(v.a.zw, v.b);
    if (max3(e) * U.comp.z <= 1.0) {
        // Nenhum canal saturado: splat bilinear 2×2.
        vec2 b = max(1.0 - abs(frag - v.a.xy), 0.0);
        return e * (b.x * b.y);
    }
    return static_eval_sat(frag, v.a.xy, e);
}

// Caso saturado com rastro (algum canal com w > 1), por fragmento. p = fragmento nas coordenadas
// (p, q); geo = (centro p, centro q, inclinação, Lm/2); dens1 = E_c/(Lm + 1).
vec3 trail_eval_sat(vec2 p, vec4 geo, vec3 dens1) {
    float hL = geo.w;
    float Lm = 2.0 * hL;
    vec3 E = dens1 * (Lm + 1.0);
    vec3 w = max(0.5 * (sqrt(Lm * Lm + 4.0 * E * U.comp.z) - Lm), vec3(1.0));
    vec3 area = w * (w + Lm);
    vec3 hq = 0.5 * (w + 1.0);
    vec3 pcc = box_center(vec3(geo.x), w + Lm);
    vec3 dp = p.x - pcc;
    vec3 half_len = hq + hL - 0.5;
    vec3 ovp = clamp(half_len + 0.5 - abs(dp), 0.0, 1.0);
    vec3 a = max(dp - 0.5, -half_len);
    vec3 b = min(dp + 0.5, half_len);
    vec3 ya = min(abs(a), hL);
    vec3 yb = min(abs(b), hL);
    vec3 ql = geo.y + geo.z * (yb * (abs(b) - 0.5 * yb) - ya * (abs(a) - 0.5 * ya)) / max(b - a, 1e-6);
    // Largura não inteira: a coluna também precisa da correção de centróide.
    ql = box_center(ql, w);
    vec3 cov = ovp * clamp(hq - abs(p.y - ql), 0.0, 1.0);
    vec3 t = smoothstep(vec3(U.comp.x), vec3(U.comp.y), w);
    if (t.r + t.g + t.b > 0.0) {
        // Cápsula: direção (1, m)/|(1, m)| nas coordenadas (p, q), meio comprimento hL·|(1, m)|.
        float k = sqrt(1.0 + geo.z * geo.z);
        vec2 dir = vec2(1.0, geo.z) / k;
        float hl = hL * k;
        vec3 R = (sqrt(max(4.0 * hl * hl + PI * area - PI * PI / 12.0, 0.0)) - 2.0 * hl) * INV_PI;
        vec2 d = p - geo.xy;
        float u = dot(d, dir);
        float s = dot(d, vec2(-dir.y, dir.x));
        float uu = u - clamp(u, -hl, hl);
        float rho = length(vec2(uu, s));
        vec2 n = rho > 1e-6 ? (uu * dir + s * vec2(-dir.y, dir.x)) / rho : vec2(1.0, 0.0);
        cov = mix(cov, edge_coverage(R - rho, n), t);
    }
    return E / area * cov;
}

vec3 trail_eval(vec2 frag, TrailV v) {
    vec2 p = v.geo.w < 0.0 ? frag.yx : frag.xy;
    vec4 geo = vec4(v.geo.xyz, abs(v.geo.w) - 1.0);
    if (max3(v.ed.rgb) * U.comp.z <= 1.0) {
        // Nenhum canal saturado (w = 1 em todos): faixa de 1 px, um cálculo escalar.
        return v.ed.rgb * band_unit(p, v.ed.a, geo);
    }
    return trail_eval_sat(p, geo, v.ed.rgb);
}

#else
// =============================================================================================
// Modo GAUSSIAN (perfil suave). Forma comum aos canais: flanco gaussiano truncado e deslocado
//   G(x) = (exp(−x²/2σ²) − c)/(1 − c) para x ≤ x_r,   c = min(cut/pico, 1/e),  x_r² = 2σ² ln(1/c)
// em função da distância x ao "núcleo": o ponto (sem rastro) ou o segmento (com rastro), menos o
// raio do platô ρc do canal. Valor do canal = P_c · G(max(dist − ρc_c, 0)).
//   não saturado: ρc = 0, P_c = E_c/(2LB + C)  (sem rastro: a gaussiana truncada de sempre)
//   saturado (P_c > S): P_c = S e ρc resolve  S·[πρc² + 2ρc(L + πB) + 2LB + C] = E_c
//   com B = ∫G dx (meia largura efetiva do flanco) e C = ∫G 2πx dx (≈ 2πσ²). σ nunca alarga.
// Sub-visíveis: mistura linear com o bilinear (faixa de 1 px com rastro), como antes.
// O platô e as pontas do segmento têm curvatura descontínua, que a amostragem no centro do pixel
// não integra bem (erro de até ~3%); onde isso existe o kernel é avaliado em 4 sub-amostras
// (±δ, ±δ), δ ≤ 1/4, com σ² reduzido de δ² para a largura total não mudar.
//
// Desempenho: no caso comum (não saturado) o vertex shader passa só escalares comuns aos canais
// e a energia RGB (8 floats sem rastro, 12 com rastro); no caso saturado (raro) o fragment shader
// recalcula a forma (gauss_shape/gauss_plateau) a partir da energia.
// =============================================================================================

const float G_DELTA = 0.25;      // deslocamento máximo das 4 sub-amostras (px)
const float G_L_RAMP = 0.15;     // rastro (px) em que δ chega ao máximo
const float G_PSI_RAMP = 1.15;   // razão pico/S em que δ chega ao máximo

struct StaticV {
    vec4 a; // centro xy, c, wg = m/(C(1 − c))   (wg < 0: caso saturado, recalculado no FS)
    vec4 b; // energia rgb, wb = 1 − m
};

struct TrailV {
    vec4 geo; // centro p, centro q, inclinação dq/dp, ±(Lm/2 + 1): negativo = p é o eixo y
    vec4 e;   // energia rgb, α = m/(den(1 − c))    (α < 0: caso saturado, recalculado no FS)
    vec4 shp; // β = (1 − m)/(Lm + 1), c, 1/(2σ²), centro p corrigido da faixa bilinear
};

StaticV static_null() {
    return StaticV(vec4(0.0), vec4(0.0));
}

TrailV trail_null() {
    return TrailV(vec4(0.0, 0.0, 0.0, 1.0), vec4(0.0), vec4(0.0, 0.0, 1.0, 0.0));
}

struct GaussShape {
    float c;     // truncamento
    float xr;    // alcance do flanco (px)
    float k2;    // 1/(2σ²)
    float delta; // deslocamento das sub-amostras
    float B;     // ∫ G dx (só calculado com rastro ou com platô)
    float den;   // 2LB + C: energia por unidade de pico sem platô
    float m;     // fração gaussiana (o resto é bilinear)
    float dpsi;  // parte de δ que vem da saturação (> 0: caso saturado)
};

// emax = energia do canal mais forte, L = comprimento do rastro (px).
void gauss_shape(float emax, float L, out GaussShape s) {
    precise float A0 = U.photo.z;
    precise float S = U.photo.w;
    precise float psi = emax / (S * (L * sqrt(A0) + A0));
    precise float dpsi = smoothstep(1.0, G_PSI_RAMP, psi);
    precise float delta = G_DELTA * max(smoothstep(0.0, G_L_RAMP, L), dpsi);
    precise float A = A0 - 2.0 * PI * delta * delta;
    precise float sA = sqrt(A);
    precise float pm = min(S, emax / (L * sA + A));
    precise float c = min(U.kern.x / pm, INV_E);
    precise float r2 = -(A * INV_PI) * log(c);
    // Piso do raio com rastro: o do kernel sem rastro da mesma estrela, até inv_half.w — abaixo
    // disso a amostragem por pixel erra a soma.
    precise float rmin2 = U.inv_half.w * U.inv_half.w;
    if (r2 < rmin2) {
        precise float cs = min(U.kern.x * A / emax, INV_E);
        precise float r2_floor = min(-(A * INV_PI) * log(cs), rmin2);
        if (r2 < r2_floor) {
            r2 = r2_floor;
            c = exp(-r2 * PI / A);
        }
    }
    precise float xr = sqrt(r2);
    precise float C = (A * (1.0 - c) - PI * r2 * c) / (1.0 - c);
    precise float m = clamp((emax - U.kern.y) * U.kern.z, 0.0, 1.0);
    // B entra na energia com rastro (2LB) e no platô (2πρc·B); sem rastro e sem platô não é usado.
    precise float B = 0.0;
    if (L > 0.0 || m * emax > S * C) {
        // erf(k) com exp(−k²) = c (Abramowitz & Stegun 7.1.26), k = x_r/(σ√2) ≥ 1.
        precise float k = sqrt(-log(c));
        precise float tt = 1.0 / (1.0 + 0.3275911 * k);
        precise float erf_k = 1.0 - ((((1.061405429 * tt - 1.453152027) * tt + 1.421413741) * tt - 0.284496736) * tt + 0.254829592) * tt * c;
        B = (0.5 * sA * erf_k - c * xr) / (1.0 - c);
    }
    s.c = c;
    s.xr = xr;
    s.k2 = PI / A;
    s.delta = delta;
    s.B = B;
    s.den = 2.0 * L * B + C;
    s.m = m;
    s.dpsi = dpsi;
}

// Pico e raio do platô por canal para a energia gaussiana eg (= m·E_c).
void gauss_plateau(vec3 eg, float L, GaussShape s, out vec3 peak, out vec3 rc) {
    precise float S = U.photo.w;
    precise float h = L + PI * s.B;
    precise vec3 p = eg / s.den;
    precise vec3 r = (sqrt(max(h * h - PI * (s.den - eg / S), 0.0)) - h) * INV_PI;
    bvec3 sat = greaterThan(p, vec3(S));
    peak = mix(p, vec3(S), sat);
    rc = mix(vec3(0.0), max(r, 0.0), sat);
}

// Raio do platô do canal mais forte (geometria), eg = m·emax.
float gauss_plateau_max(float eg, float L, GaussShape s) {
    precise float S = U.photo.w;
    if (!(eg > S * s.den)) {
        return 0.0;
    }
    precise float h = L + PI * s.B;
    precise float r = (sqrt(max(h * h - PI * (s.den - eg / S), 0.0)) - h) * INV_PI;
    return max(r, 0.0);
}

// Caso saturado: alguma parte da forma depende do canal (platô) ou há sub-amostras pela saturação.
bool gauss_saturated(float emax, GaussShape s) {
    return s.dpsi > 0.0 || s.m * emax > U.photo.w * s.den;
}

float static_half_side(vec3 energy) {
    precise float emax = max3(energy);
    GaussShape s;
    gauss_shape(emax, 0.0, s);
    if (!(s.m > 0.0)) {
        return 1.0;
    }
    precise float reach = gauss_plateau_max(s.m * emax, 0.0, s) + s.xr + s.delta;
    return max(reach, 1.0);
}

void static_kernel(vec3 energy, vec2 center, out StaticV v) {
    precise float emax = max3(energy);
    GaussShape s;
    gauss_shape(emax, 0.0, s);
    precise float wg = s.m / (s.den * (1.0 - s.c));
    v.a = vec4(center, s.c, gauss_saturated(emax, s) ? -1.0 : wg);
    v.b = vec4(energy, 1.0 - s.m);
}

void trail_kernel(vec3 energy, vec2 px_open, vec2 px_now, out TrailGeo g, out TrailV v) {
    precise vec2 delta = px_now - px_open;
    precise vec2 center = 0.5 * (px_now + px_open);
    precise float L = length(delta);
    precise vec2 ad = abs(delta);
    precise float Lm = max(ad.x, ad.y);
    bool swap = ad.y > ad.x;
    precise vec2 dir = vec2(1.0, 0.0);
    precise float m = 0.0;
    if (L > 1e-4) {
        dir = delta / L;
        m = swap ? delta.x / delta.y : delta.y / delta.x;
    } else {
        L = 0.0;
        Lm = 0.0;
    }
    precise float emax = max3(energy);
    GaussShape s;
    gauss_shape(emax, L, s);
    float pc = swap ? center.y : center.x;
    float qc = swap ? center.x : center.y;
    precise float alpha = s.m / (s.den * (1.0 - s.c));
    v.geo = vec4(pc, qc, m, swap ? -(0.5 * Lm + 1.0) : 0.5 * Lm + 1.0);
    v.e = vec4(energy, gauss_saturated(emax, s) ? -1.0 : alpha);
    v.shp = vec4((1.0 - s.m) / (Lm + 1.0), s.c, s.k2, box_center(pc, Lm + 1.0));
    // Geometria.
    precise float q1 = abs(dir.x) + abs(dir.y);
    precise float sq = s.m < 1.0 ? (Lm > 0.0 ? 1.125 : 1.0) : 0.0;
    precise float reach = s.m > 0.0 ? gauss_plateau_max(s.m * emax, L, s) + s.xr : 0.0;
    g.center = center;
    g.dir = dir;
    g.ext = vec2(0.5 * L + max(sq * q1, reach + 1.4143 * s.delta), max(sq * q1, reach + 1.4143 * s.delta));
    g.half_side = 0.5 * Lm + max(sq, reach + s.delta);
}

// Uma amostra do perfil sem rastro: d = posição − centro.
vec3 gauss_tap(vec2 d, vec3 rc, float c, float k2) {
    vec3 x = max(length(d) - rc, 0.0);
    return max(exp(-x * x * k2) - c, 0.0);
}

// Caso saturado sem rastro: recalcula a forma a partir da energia.
vec3 static_eval_sat(vec2 d, vec3 energy) {
    GaussShape s;
    gauss_shape(max3(energy), 0.0, s);
    vec3 peak;
    vec3 rc;
    gauss_plateau(s.m * energy, 0.0, s, peak, rc);
    vec3 g;
    float delta = s.delta;
    if (delta > 0.0) {
        g = 0.25 * (gauss_tap(d + vec2(-delta, -delta), rc, s.c, s.k2) + gauss_tap(d + vec2(delta, -delta), rc, s.c, s.k2)
            + gauss_tap(d + vec2(-delta, delta), rc, s.c, s.k2) + gauss_tap(d + vec2(delta, delta), rc, s.c, s.k2));
    } else {
        g = gauss_tap(d, rc, s.c, s.k2);
    }
    vec2 b = max(1.0 - abs(d), 0.0);
    return peak / (1.0 - s.c) * g + (1.0 - s.m) * energy * (b.x * b.y);
}

vec3 static_eval(vec2 frag, StaticV v) {
    vec2 d = frag - v.a.xy;
    if (v.a.w < 0.0) {
        return static_eval_sat(d, v.b.rgb);
    }
    // Não saturado: a gaussiana truncada de sempre (σ² = A0/2π), uma amostra, + bilinear.
    float g = max(exp(-dot(d, d) * (PI / U.photo.z)) - v.a.z, 0.0);
    vec2 b = max(1.0 - abs(d), 0.0);
    return v.b.rgb * (v.a.w * g + v.b.w * (b.x * b.y));
}

// Uma amostra do perfil com rastro: d = posição − centro, nas coordenadas (p, q);
// dir = (direção, meio comprimento).
float gauss_seg_dist2(vec2 d, vec3 dir) {
    float u = dot(d, dir.xy);
    float s = dot(d, vec2(-dir.y, dir.x));
    float uu = u - clamp(u, -dir.z, dir.z);
    return uu * uu + s * s;
}

vec3 gauss_seg_tap_sat(vec2 d, vec3 dir, vec3 rc, float c, float k2) {
    vec3 x = max(sqrt(gauss_seg_dist2(d, dir)) - rc, 0.0);
    return max(exp(-x * x * k2) - c, 0.0);
}

float gauss_seg_tap(vec2 d, vec3 dir, float c, float k2) {
    return max(exp(-gauss_seg_dist2(d, dir) * k2) - c, 0.0);
}

vec3 trail_eval(vec2 frag, TrailV v) {
    vec2 p = v.geo.w < 0.0 ? frag.yx : frag.xy;
    vec4 geo = vec4(v.geo.xyz, abs(v.geo.w) - 1.0);
    // Segmento nas coordenadas (p, q): direção (1, m)/|(1, m)|, meio comprimento (Lm/2)·|(1, m)|.
    float k = sqrt(1.0 + geo.z * geo.z);
    vec3 dir = vec3(vec2(1.0, geo.z) / k, geo.w * k);
    float L = 2.0 * dir.z;
    vec2 d = p - geo.xy;
    vec3 rgb = vec3(0.0);
    if (v.e.w < 0.0) {
        // Caso saturado: recalcula a forma a partir da energia.
        GaussShape s;
        gauss_shape(max3(v.e.rgb), L, s);
        vec3 peak;
        vec3 rc;
        gauss_plateau(s.m * v.e.rgb, L, s, peak, rc);
        float delta = s.delta;
        vec3 g;
        if (delta > 0.0) {
            g = 0.25 * (gauss_seg_tap_sat(d + vec2(-delta, -delta), dir, rc, s.c, s.k2) + gauss_seg_tap_sat(d + vec2(delta, -delta), dir, rc, s.c, s.k2)
                + gauss_seg_tap_sat(d + vec2(-delta, delta), dir, rc, s.c, s.k2) + gauss_seg_tap_sat(d + vec2(delta, delta), dir, rc, s.c, s.k2));
        } else {
            g = gauss_seg_tap_sat(d, dir, rc, s.c, s.k2);
        }
        rgb = peak / (1.0 - s.c) * g;
        if (s.m < 1.0) {
            rgb += (1.0 - s.m) / (2.0 * geo.w + 1.0) * v.e.rgb * band_unit(p, v.shp.w, geo);
        }
        return rgb;
    }
    float w = 0.0;
    if (v.e.w > 0.0) {
        // Não saturado: δ só pelo rastro (a parte pela saturação é zero aqui).
        float delta = G_DELTA * smoothstep(0.0, G_L_RAMP, L);
        float c = v.shp.y;
        float k2 = v.shp.z;
        float g;
        if (delta > 0.0) {
            g = 0.25 * (gauss_seg_tap(d + vec2(-delta, -delta), dir, c, k2) + gauss_seg_tap(d + vec2(delta, -delta), dir, c, k2)
                + gauss_seg_tap(d + vec2(-delta, delta), dir, c, k2) + gauss_seg_tap(d + vec2(delta, delta), dir, c, k2));
        } else {
            g = gauss_seg_tap(d, dir, c, k2);
        }
        w = v.e.w * g;
    }
    if (v.shp.x > 0.0) {
        w += v.shp.x * band_unit(p, v.shp.w, geo);
    }
    return v.e.rgb * w;
}

#endif // SV_GAUSSIAN

// ---------------------------------------------------------------------------------------------
// Estrelas de chunk (vertex shaders). A energia RGB e os descartes são os mesmos nos três pipelines.
// ---------------------------------------------------------------------------------------------

// Energia em V sem cor e sem extinção: lum_v · exposure/(4π d²). É a grandeza do corte.
float star_energy_v(uint packed, float d2) {
    precise float ev = star_lum_exposed(packed) / d2;
    return ev;
}

// Corte e energia RGB da estrela — o MESMO cálculo em todos os vertex shaders (pontos,
// pontos-com-rastro, quads e near). Regra (igual à da luz não resolvida, que integra o resto):
// a estrela é desenhada sse a sua magnitude aparente V com extinção ≤ m_lim, i.e.
//   ev · T_V ≥ e_cut_v,     T_V = 10^(−0.4·A_V)
// e a energia do canal c é ev · cor_c(LUT) · T_c, T_c = 10^(−0.4·A_V·k_c) (k_c: GM_EXT_K_*).
// Sem poeira A_V = 0. A_V vem do campo de extinção (uma amostra trilinear) no ponto `rel`
// (estrela − câmera no fechamento), corrigido para a câmera do campo. `ev` já passou pelo corte
// sem extinção (T ≤ 1), feito antes pelo chamador para economizar a amostra nas estrelas fracas.
// Um termo extra de energia por estrela entra AQUI (depois do corte), sem tocar nos kernels.
// Saída: rgb = energia, a = ev · T_V.
bool star_energy(float ev, vec3 color, vec3 rel, out vec4 energy) {
    precise float evx = ev;
    precise vec3 t = vec3(1.0);
    if (U.sky0.w != 0.0) {
        float av = textureLod(u_ext_field, sky_field_uvw(rel + U.sky0.xyz, U.sky1, U.sky2), 0.0).r;
        float lv = max(av, 0.0) * SKY_MAG_LOG2;
        evx = ev * exp2(-lv);
        t = exp2(-lv * vec3(GM_EXT_K_R, GM_EXT_K_G, GM_EXT_K_B));
        if (!(evx >= U.photo.y)) {
            return false;
        }
    }
    precise vec3 e = ev * color * t;
    // Energia FÍSICA. A compressão (FrameParams::compression) é aplicada só no passe brilhante
    // (fx_split em fx.glsl): toda estrela acima do joelho tem needs_bright (U.fx0.z ≤ joelho).
    energy = vec4(e, evx);
    return true;
}

struct StaticStar {
    vec2 center;     // px
    vec3 energy;     // energia RGB total
    float half_side; // meio-lado do quadrado que cobre a estrela
};

// Draw sem rastro (rastro máximo < 0.5 px): desenhado no meio do obturador.
// da.xyz = offset no meio do obturador, da.w = near_radius²; db.xyz = offset_now − offset_mid.
bool eval_static_star(vec3 pos, uint packed, vec4 da, vec4 db, out StaticStar s) {
    precise vec3 rel_mid = pos + da.xyz;
    precise vec3 rel_now = rel_mid + db.xyz;
    precise float d2 = dot(rel_now, rel_now);
    precise float ev = star_energy_v(packed, d2);
    precise vec3 pc = U.view_mid * rel_mid;
    if (!(ev >= U.photo.y) || d2 < da.w || pc.z >= 0.0) {
        return false;
    }
    vec4 e;
    if (!star_energy(ev, star_color(packed), rel_now, e)) {
        return false;
    }
    s.center = project_px(pc);
    s.energy = e.rgb;
    s.half_side = static_half_side(e.rgb);
    return true;
}

struct TrailStar {
    vec3 energy;
    vec2 px_open;
    vec2 px_now;
};

// Draw com rastro. da.xyz = offset_now, da.w = near_radius²; db.xyz = offset_open.
bool eval_trail_star(vec3 pos, uint packed, vec4 da, vec4 db, out TrailStar s) {
    precise vec3 rel_now = pos + da.xyz;
    precise vec3 rel_open = pos + db.xyz;
    precise float d2 = dot(rel_now, rel_now);
    precise float ev = star_energy_v(packed, d2);
    precise vec3 pc_now = U.view_now * rel_now;
    precise vec3 pc_open = U.view_open * rel_open;
    if (!(ev >= U.photo.y) || d2 < da.w || pc_now.z >= 0.0 || pc_open.z >= 0.0) {
        return false;
    }
    vec4 e;
    if (!star_energy(ev, star_color(packed), rel_now, e)) {
        return false;
    }
    s.energy = e.rgb;
    s.px_open = project_px(pc_open);
    s.px_now = project_px(pc_now);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Disco de estrela próxima: perfil radial (escurecimento de borda linear × cobertura suave de
// 2 px de largura, da ordem da PSF). Usado pelo VS (normalização numérica) e pelo FS.
// ---------------------------------------------------------------------------------------------
float disc_coverage(float rho, float r) {
    return 1.0 - smoothstep(r - 1.0, r + 1.0, rho);
}

// O limbo é avaliado com o raio externo da rampa de cobertura (r + 1): assim o perfil × cobertura
// é suave (sem a cúspide da raiz em ρ = r), o que importa para discos de poucos pixels.
float disc_limb(float rho, float r, float u) {
    float re = r + 1.0;
    float mu = sqrt(max(1.0 - (rho * rho) / (re * re), 0.0));
    return 1.0 - u + u * mu;
}

// ∫ limb·coverage·2πρ dρ: parte interna (cobertura 1) analítica + rampa por quadratura.
float disc_integral(float r, float u) {
    float a = max(r - 1.0, 0.0);
    float re = r + 1.0;
    float q = a / re;
    float inner = (1.0 - u) * PI * a * a + u * (2.0 * PI / 3.0) * re * re * (1.0 - pow(max(1.0 - q * q, 0.0), 1.5));
    const int N = 48;
    float h = (r + 1.0 - a) / float(N);
    float acc = 0.0;
    for (int i = 0; i < N; i++) {
        float rho = a + (float(i) + 0.5) * h;
        acc += disc_limb(rho, r, u) * disc_coverage(rho, r) * rho;
    }
    return inner + 2.0 * PI * h * acc;
}

#endif
