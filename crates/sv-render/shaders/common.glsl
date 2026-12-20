// Código compartilhado por TODOS os shaders de estrelas (chunks: pontos, pontos-com-rastro e
// quads; lista near). Decodificação de GpuStar, energia, núcleo das estrelas fracas, classificação
// ponto/quad e avaliação do núcleo no fragment shader. Ver docs/DESIGN.md, "Renderização de estrelas".
//
// Unidades: energia HDR com o branco da tela = 1 (o sensor é linear e só a composição recorta).
//
// Núcleo (a PSF do instrumento no regime fraco, abaixo de E0 = Tuning::fx_start; acima disso a
// estrela vai para o passe brilhante, psf.glsl / fx.glsl):
//
//   struct StaticV / TrailV            dados "flat" do vertex para o fragment shader
//   STATIC_HALF_SIDE                   meio-lado do ponto que cobre a estrela sem rastro (1 px)
//   void  static_kernel(energy, center, out StaticV)
//   void  trail_kernel(energy, px_open, px_now, out TrailGeo, out TrailV)
//   vec3  static_eval(frag, StaticV)   valor RGB do pixel (já em unidades de energia)
//   vec3  trail_eval(frag, TrailV)
//
// Sem rastro: splat bilinear 2×2 (soma e centróide exatos em qualquer posição sub-pixel). Com
// rastro: faixa de 1 px ao longo do segmento amostrada por área (band_unit). Nenhum dos dois
// depende da energia: a forma é fixa e o valor do pixel é proporcional a ela.
//
// `energy` é a energia RGB total da estrela neste quadro (já com a extinção): calculada num único
// lugar (`star_energy`); nada aqui depende de como ela foi obtida.
#ifndef SV_COMMON_GLSL
#define SV_COMMON_GLSL

// Só as constantes de extinção por canal (GM_EXT_K_*) são usadas aqui; o resto é eliminado.
#include "galaxy_model.glsl"
#include "sky.glsl"

const float PI = 3.14159265358979323846;

layout(set = 0, binding = 0, std140) uniform FrameUbo {
    mat3 view_now;   // mundo -> câmera no fechamento do obturador
    mat3 view_open;  // idem na abertura (= view_now sem motion blur)
    mat3 view_mid;   // média das duas (draws sem rastro são desenhados no meio do obturador)
    vec4 proj;       // x = distância focal em px, y = W/2, z = H/2, w = folga do gl_PointSize
    vec4 inv_half;   // x = 2/W, y = 2/H, z = lado máximo de ponto (px), w = livre
    vec4 photo;      // x = log2(exposure/(4π)) − 32, y = e_cut_v, z = exposure/(4π), w = livre
    vec4 near;       // xyz = near_offset_open, w = coeficiente de escurecimento de borda
    vec4 sky0;       // xyz = câmera (fechamento) − câmera do campo de extinção (pc), w = poeira (0/1)
    vec4 sky1;       // P0 do campo (sky.glsl)
    vec4 sky2;       // P1 do campo (sky.glsl)
    // PSF do instrumento (fx.glsl, psf.glsl; energias por canal, branco = 1):
    vec4 fx0;        // x = modo (1 telescópio, 2 olho), y = E0 (limiar do passe brilhante), zw = livres
    vec4 fx1;        // x = fração máx. nos raios, y = fração máx. no brilho difuso (halo/anel), z = nº de raios, w = corte de truncamento (energia/px)
    vec4 fx2;        // x = r0 dos raios (px, em 549 nm), y = escala do brilho difuso (px: raio do halo / raio do anel), z = largura relativa do anel, w = alcance máximo (px)
    vec4 fx3;        // x = início dos raios (fração do meio-lado do núcleo), y = Σ pesos das agulhas (olho), zw = livres
    vec4 psf[7];     // PSF física do telescópio (psf.glsl / src/psf.rs)
    vec4 psf_tab[384]; // 6 tabelas de 64 (src/psf.rs, psf.glsl)
    vec4 eye[2];       // PSF do olho (src/eye.rs, psf.glsl)
    vec4 eye_tab[64];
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
// ou recebe a PSF do instrumento (maior canal > E0 = U.fx0.y). A MESMA função em todos os vertex
// shaders de chunks (pontos e quads recusam, o passe brilhante aceita).
bool needs_bright(vec3 energy, float half_side) {
    return is_big(half_side) || max3(energy) > U.fx0.y;
}

// Retângulo orientado (quads) e quadrado alinhado aos eixos (pontos) que cobrem uma estrela com rastro.
struct TrailGeo {
    vec2 center;     // px
    vec2 dir;        // direção do rastro (unitária)
    vec2 ext;        // meia-extensão ao longo de dir / perpendicular
    float half_side; // meio-lado do quadrado alinhado aos eixos
};

// ---------------------------------------------------------------------------------------------
// Núcleo das estrelas fracas, amostrado POR ÁREA (soma exata sobre a grade de pixels).
// ---------------------------------------------------------------------------------------------

// Uma caixa 1-D de largura s ≥ 1 amostrada por área (cobertura = clamp((s+1)/2 − |d|, 0, 1)) soma
// exatamente s para qualquer posição, mas o centróide da imagem amostrada só coincide com o
// centro da caixa quando s é inteiro (erro de até 0.086 px). Esta função devolve ONDE pôr o
// centro da caixa para que o centróide amostrado seja exatamente y0 (inversa fechada do mapa
// centro -> centróide, que é linear por partes e crescente). Com s inteiro devolve y0.
// Coordenadas como gl_FragCoord: o pixel k cobre [k, k+1] e tem centro em k + 0.5.
float box_center(float y0, float s) {
    float n = floor(s);
    float f = s - n;
    float T0 = n * (0.5 * (n - 1.0) + f);
    float y = y0 - 0.5;                // em unidades de "centro de pixel = inteiro"
    float kL = floor(y - T0 / s);      // pixel que contém a borda esquerda da caixa
    float T = s * (y - kL);
    float T1 = T0 + n * (1.0 - f);
    // a = posição da borda esquerda dentro do pixel kL (0 … 1)
    float a = mix((T - T0) / n, (1.0 - f) + (T - T1) / (n + 1.0), step(T1, T));
    return kL + a + 0.5 * s;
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

// Desempenho: o vertex shader passa só o mínimo (5 floats sem rastro, 8 com rastro); cada float a
// mais de varying custa caro com dezenas de milhões de estrelas.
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

// Meio-lado do ponto que cobre o splat bilinear 2×2.
const float STATIC_HALF_SIDE = 1.0;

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
    // Geometria: meio-lado 1 px em volta do segmento; +0.125 = folga da correção de centróide
    // (box_center desloca a faixa em até 0.086 px quando Lm não é inteiro).
    precise float q1 = abs(dir.x) + abs(dir.y);
    precise float sq = Lm > 0.0 ? 1.125 : 1.0;
    g.center = center;
    g.dir = dir;
    g.ext = vec2(0.5 * L + sq * q1, sq * q1);
    g.half_side = 0.5 * Lm + sq;
}

vec3 static_eval(vec2 frag, StaticV v) {
    vec2 b = max(1.0 - abs(frag - v.a.xy), 0.0);
    return vec3(v.a.zw, v.b) * (b.x * b.y);
}

vec3 trail_eval(vec2 frag, TrailV v) {
    vec2 p = v.geo.w < 0.0 ? frag.yx : frag.xy;
    vec4 geo = vec4(v.geo.xyz, abs(v.geo.w) - 1.0);
    return v.ed.rgb * band_unit(p, v.ed.a, geo);
}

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
    s.half_side = STATIC_HALF_SIDE;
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
// meia-largura bw ≥ 1 px, da ordem da PSF: o FWHM do núcleo no telescópio, a borda do olho).
// Usado pelo VS (normalização numérica) e pelo FS.
// ---------------------------------------------------------------------------------------------
float disc_coverage(float rho, float r, float bw) {
    return 1.0 - smoothstep(r - bw, r + bw, rho);
}

// O limbo é avaliado com o raio externo da rampa de cobertura (r + bw): assim o perfil × cobertura
// é suave (sem a cúspide da raiz em ρ = r), o que importa para discos de poucos pixels.
float disc_limb(float rho, float r, float u, float bw) {
    float re = r + bw;
    float mu = sqrt(max(1.0 - (rho * rho) / (re * re), 0.0));
    return 1.0 - u + u * mu;
}

// ∫ limb·coverage·2πρ dρ: parte interna (cobertura 1) analítica + rampa por quadratura.
float disc_integral(float r, float u, float bw) {
    float a = max(r - bw, 0.0);
    float re = r + bw;
    float q = a / re;
    float inner = (1.0 - u) * PI * a * a + u * (2.0 * PI / 3.0) * re * re * (1.0 - pow(max(1.0 - q * q, 0.0), 1.5));
    const int N = 48;
    float h = (r + bw - a) / float(N);
    float acc = 0.0;
    for (int i = 0; i < N; i++) {
        float rho = a + (float(i) + 0.5) * h;
        acc += disc_limb(rho, r, u, bw) * disc_coverage(rho, r, bw) * rho;
    }
    return inner + 2.0 * PI * h * acc;
}

#endif
