#version 460
// Lista near: uma instância por estrela (NearStar, 32 bytes, posição exata relativa à câmera),
// 6·(1 + n_raios) vértices (TRIANGLE_LIST). Parte 0: disco com escurecimento de borda + PSF (o
// kernel do modo ativo) + brilho difuso / PSF física do instrumento; partes 1…: raios (fx.glsl,
// olho) ou braços dos picos (psf.glsl, telescópio). Blend
// pré-multiplicado, de longe para perto (só o disco tem alfa).
#include "psf.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in float in_lum;
layout(location = 2) in float in_radius;
layout(location = 3) in float in_teff;

layout(location = 0) flat out TrailV v_k;    // parte PSF (energia já multiplicada por 1 − f)
layout(location = 4) flat out FxV v_fx;      // brilho difuso (parte 0) / raio (partes 1…)
layout(location = 7) flat out vec4 v_disc;   // intensidade central RGB do disco, raio (px)
layout(location = 8) flat out vec3 v_c;      // centro (px), fração da energia no disco (0 = só PSF)
layout(location = 9) flat out int v_part;
layout(location = 10) flat out vec4 v_psf;  // telescópio, parte 0: energia que falta (centro)

void main() {
    int part = gl_VertexIndex / 6;
    vec2 corner = FX_CORNERS[gl_VertexIndex % 6];
    vec3 rel_now = in_pos;
    vec3 rel_open = in_pos + U.near.xyz;
    float d2 = dot(rel_now, rel_now);
    float t = clamp(log2(in_teff * 1e-3) * (1.0 / 6.0), 0.0, 1.0) * 255.0;
    float ev = in_lum * U.kern.w / d2;
    vec3 pc_now = U.view_now * rel_now;
    vec3 pc_open = U.view_open * rel_open;
    v_k = trail_null();
    v_fx = fx_null();
    v_disc = vec4(0.0);
    v_c = vec3(0.0);
    v_part = part;
    v_psf = vec4(0.0);
    // O mesmo corte (V com extinção ≤ m_lim) e a mesma energia das estrelas de chunk.
    vec4 e4 = vec4(0.0);
    if (!(ev >= U.photo.y) || pc_now.z >= 0.0 || pc_open.z >= 0.0 || !star_energy(ev, lut_color(t), rel_now, e4)) {
        gl_Position = CULL_POS;
        return;
    }
    if (part > fx_rays()) {
        gl_Position = CULL_POS;
        return;
    }
    // Raio angular -> pixels (tangente do raio angular × distância focal).
    float R = in_radius;
    float r_px = min(U.proj.x * R / sqrt(max(d2 - R * R, 1e-30)), 1e6);
    float f = smoothstep(0.5, 1.5, r_px);
    // PSF abaixo do corte não se desenha: essa energia vai inteira para o disco.
    if (f > 0.0 && (1.0 - f) * e4.a < U.photo.y) {
        f = 1.0;
    }
    vec2 px_open = project_px(pc_open);
    vec2 px_now = project_px(pc_now);
    float L = length(px_now - px_open);
    TrailGeo g;
    g.center = 0.5 * (px_now + px_open);
    g.dir = vec2(1.0, 0.0);
    g.ext = vec2(0.0);
    g.half_side = 0.0;
    vec2 pos;
    float reach;
    vec3 energy;
    if (fx_mode() == 1) {
        // Telescópio: a parte não resolvida (1 − f) recebe a PSF física (misturada ao kernel
        // compacto entre E0 e 4·E0); o disco resolvido fica sem picos.
        vec3 ed = fx_scale_c2(e4.rgb);
        vec3 e_pt = ed * (1.0 - f);
        float beta = psf_beta(max3(e4.rgb) * (1.0 - f));
        FxV pv;
        vec3 miss;
        bool vis = psf_part(part, corner, e_pt * beta, true, px_open, px_now, pv, miss, reach, pos);
        v_fx = pv;
        if (part > 0) {
            gl_Position = vis ? px_to_clip(pos) : CULL_POS;
            return;
        }
        v_fx.b.w = max3(e4.rgb) > U.fx0.w ? 1.0 : 0.0;
        v_psf = vec4(miss, 0.0);
        if (f < 1.0 && beta < 1.0) {
            trail_kernel(e_pt * (1.0 - beta), px_open, px_now, g, v_k);
        }
        energy = ed;
    } else {
        FxSplit sp = fx_split(e4.rgb);
        if (part > 0 && !(max3(sp.rays) > 0.0)) {
            gl_Position = CULL_POS;
            return;
        }
        // Núcleo: o que sobra para o disco + PSF.
        energy = sp.core;
        // Início dos raios pela energia-base do núcleo; disco resolvido: saem da borda do disco.
        float core_half = max(f < 1.0 ? static_half_side(energy * (1.0 - f)) : 0.0, r_px);
        float a = fx_ray_start(core_half, f > 0.0 ? r_px : 0.0);
        if (part > 0) {
            uint seed = sky_hash(floatBitsToUint(in_lum) ^ sky_hash(floatBitsToUint(in_teff)));
            bool vis = fx_ray_vertex(part, corner, sp.rays, 1.0, px_open, px_now, a, seed, pos, v_fx);
            gl_Position = vis ? px_to_clip(pos) : CULL_POS;
            return;
        }
        // Agulhas invisíveis (olho): a energia volta para o núcleo.
        energy += sp.rays * fx_hidden_frac(max3(sp.rays), a);
        if (f < 1.0) {
            trail_kernel(energy * (1.0 - f), px_open, px_now, g, v_k);
        }
        reach = max3(sp.glow) > 0.0 ? fx_glow_reach(sp.glow) : 0.0;
        v_fx.a = vec4(g.center, px_now - px_open);
        v_fx.b = vec4(sp.glow, sp.compressed ? 1.0 : 0.0);
    }
    if (f > 0.0) {
        v_disc = vec4(energy * (f / disc_integral(r_px, U.near.w)), r_px);
        g.ext = max(g.ext, vec2(r_px + 1.0));
    }
    v_c = vec3(g.center, f);
    vec2 ext = max(g.ext, vec2(reach + 0.5 * L, reach));
    vec2 perp = vec2(-g.dir.y, g.dir.x);
    pos = g.center + g.dir * (corner.x * (ext.x + QUAD_PAD)) + perp * (corner.y * (ext.y + QUAD_PAD));
    gl_Position = px_to_clip(pos);
}
