#version 460
// PASSE BRILHANTE: o prefixo brilhante dos draws de chunk (estrelas que não cabem num ponto ou que
// recebem a PSF do instrumento — needs_bright, a mesma classificação que os pontos/quads usam para
// recusá-las). Instanciado, uma instância por estrela, em dois draws (TRIANGLE_LIST): draw 0 =
// parte 0 (núcleo: PSF do instrumento misturada ao núcleo fraco, + anel do olho), 6 vértices;
// draw 1 = partes 1… (raios do olho, fx.glsl / braços dos picos do telescópio, psf.glsl),
// 6·n_raios vértices, só para as estrelas que a seleção marcou com BRIGHT_ARMS.
#include "psf.glsl"

struct BrightDraw {
    vec4 a; // modo 0: xyz = offset_mid;              modo 1: xyz = offset_now.  w = near_radius²
    vec4 b; // modo 0: xyz = offset_now − offset_mid; modo 1: xyz = offset_open. w = modo (0 sem rastro, 1 com rastro)
    uvec4 c; // x = primeira estrela, y = nº do prefixo, z = início na numeração global (star_bright_cull.comp)
};
layout(set = 0, binding = 4, std430) readonly buffer BrightDraws {
    BrightDraw d[];
} BD;

struct Star {
    vec3 pos;
    uint packed;
};
layout(set = 0, binding = 6, std430) readonly buffer Stars {
    Star s[];
} ST;

// Lista compacta montada por star_bright_cull.comp: (estrela, draw | BRIGHT_ARMS) por instância;
// draw 0 (núcleos) lê do começo, draw 1 (raios/braços) do fim para trás.
layout(set = 0, binding = 8, std430) readonly buffer BrightList {
    uvec2 e[];
} BL;

layout(location = 0) flat out TrailV v_k;
layout(location = 4) flat out FxV v_fx;
layout(location = 7) flat out int v_part;
layout(location = 8) flat out vec4 v_psf;  // parte 0: telescópio = energia que falta (centro); olho = energia da PSF do olho

void main() {
    bool arm_draw = gl_DrawID != 0;
    uvec2 entry = BL.e[arm_draw ? uint(BL.e.length()) - 1u - uint(gl_InstanceIndex) : uint(gl_InstanceIndex)];
    bool arms = (entry.y & BRIGHT_ARMS) != 0u;
    BrightDraw D = BD.d[entry.y & ~BRIGHT_ARMS];
    vec3 in_pos = ST.s[entry.x].pos;
    uint in_packed = ST.s[entry.x].packed;
    int part = arm_draw ? 1 + gl_VertexIndex / 6 : 0;
    vec2 corner = FX_CORNERS[gl_VertexIndex % 6];
    v_part = part;
    v_k = trail_null();
    v_fx = fx_null();
    v_psf = vec4(0.0);
    vec3 energy;
    vec2 px_open;
    vec2 px_now;
    bool ok;
    if (D.b.w == 0.0) {
        // Sem rastro: a mesma avaliação/classificação do shader de pontos.
        StaticStar s;
        ok = eval_static_star(in_pos, in_packed, D.a, D.b, s) && needs_bright(s.energy, s.half_side);
        energy = s.energy;
        px_open = s.center;
        px_now = s.center;
    } else {
        // Com rastro: a mesma dos pontos-com-rastro / quads.
        TrailStar s;
        ok = eval_trail_star(in_pos, in_packed, D.a, D.b, s);
        if (ok) {
            TrailGeo g0;
            TrailV k0;
            trail_kernel(s.energy, s.px_open, s.px_now, g0, k0);
            ok = needs_bright(s.energy, g0.half_side);
        }
        energy = s.energy;
        px_open = s.px_open;
        px_now = s.px_now;
    }
    if (!ok || part > fx_rays()) {
        gl_Position = CULL_POS;
        return;
    }
    vec2 pos;
    TrailGeo g;
    // PSF física misturada ao núcleo fraco entre E0 e 4·E0 (psf_beta).
    float beta = psf_beta(max3(energy));
    if (fx_mode() == 1) {
        // Telescópio: PSF física (psf.glsl).
        FxV pv;
        vec3 miss;
        float reach;
        vec3 disc_unused;
        bool vis = psf_part(part, corner, energy * beta, arms, vec3(0.0), px_open, px_now, pv, miss, disc_unused, reach, pos);
        v_fx = pv;
        if (part > 0) {
            gl_Position = vis ? px_to_clip(pos) : CULL_POS;
            return;
        }
        v_psf = vec4(miss, 0.0);
        vec2 delta = px_now - px_open;
        float L = length(delta);
        g.center = 0.5 * (px_open + px_now);
        g.dir = L > 1e-4 ? delta / L : vec2(1.0, 0.0);
        g.ext = vec2(0.5 * L, 0.0);
        if (beta < 1.0) {
            trail_kernel(energy * (1.0 - beta), px_open, px_now, g, v_k);
        }
        vec2 ext = max(g.ext, vec2(reach + 0.5 * L, reach));
        vec2 perp = vec2(-g.dir.y, g.dir.x);
        pos = g.center + g.dir * (corner.x * (ext.x + QUAD_PAD)) + perp * (corner.y * (ext.y + QUAD_PAD));
        gl_Position = px_to_clip(pos);
        return;
    }
    // Olho: divisão de fx_split (núcleo / agulhas / anel); o núcleo é a PSF física do olho (ponto +
    // ofuscamento da CIE, eye_*).
    FxSplit sp = fx_split(energy);
    if (part > 0 && !(max3(sp.rays) > 0.0)) {
        gl_Position = CULL_POS;
        return;
    }
    // Início dos raios: fração do meio-lado do núcleo fraco (sem as agulhas invisíveis, que só a
    // parte 0 soma).
    vec3 e_core = sp.core;
    float a = fx_ray_start(STATIC_HALF_SIDE, 0.0);
    if (part > 0) {
        bool vis = fx_ray_vertex(part, corner, sp.rays, 1.0, px_open, px_now, a, fx_seed(in_pos), pos, v_fx);
        gl_Position = vis ? px_to_clip(pos) : CULL_POS;
        return;
    }
    // Raios fora do draw dos raios (a seleção não marcou), invisíveis e o começo dos visíveis: a
    // energia volta ao núcleo.
    e_core += sp.rays * (arms ? fx_hidden(sp.rays, a, fx_seed(in_pos)) : vec3(1.0));
    vec2 delta = px_now - px_open;
    float L = length(delta);
    g.center = 0.5 * (px_open + px_now);
    g.dir = L > 1e-4 ? delta / L : vec2(1.0, 0.0);
    g.ext = vec2(0.5 * L, 0.0);
    if (beta < 1.0) {
        trail_kernel(e_core * (1.0 - beta), px_open, px_now, g, v_k);
    }
    float reach = max3(sp.glow) > 0.0 ? fx_glow_reach() : 0.0;
    v_fx.a = vec4(g.center, delta);
    v_fx.b = vec4(sp.glow, 0.0);
    vec3 disc_unused;
    vec2 rs = eye_setup(e_core * beta, vec3(0.0), disc_unused);
    v_fx.c = vec4(rs, 0.0, 0.0);
    v_psf = vec4(e_core * beta, 0.0);
    reach = max(reach, rs.x + 1.0);
    vec2 ext = max(g.ext, vec2(reach + 0.5 * L, reach));
    vec2 perp = vec2(-g.dir.y, g.dir.x);
    pos = g.center + g.dir * (corner.x * (ext.x + QUAD_PAD)) + perp * (corner.y * (ext.y + QUAD_PAD));
    gl_Position = px_to_clip(pos);
}
